#!/usr/bin/env python3
"""Generate one LLaMA-Factory training YAML per (model, condition) from a single shared recipe.

The YAMLs follow the layout of LLaMA-Factory's own examples (examples/train_lora/qwen3vl_lora_sft.yaml):
### model / method / dataset / output / train / eval. Every hyperparameter that matters for a fair
comparison is set once here and is identical for all models; MODELS only carries what must differ
(HF id, chat template) and how the fixed effective batch is split into per-device batch x gradient
accumulation to fit memory. Edit here and regenerate — never hand-edit the YAMLs.

    python make_configs.py                                  # all models x 4 conditions, full train set
    python make_configs.py --models qwen3vl_4b --conditions no_metadata --lr 5e-5 2e-4  # LR sweep
    python make_configs.py --models qwen3vl_4b --conditions no_metadata --smoke         # 20-step smoke test
    python make_configs.py --conditions mix_nm50_dem50                  # a metadata mix

Output: configs/<run_tag>/<model>__<condition>.yaml. Run with run_train.sh (at most 2 GPUs).
Paths are site-specific; override them with --data-dir / --runs-dir / --image-root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")
IMAGE_ROOT = Path("/path/to/Clip_Fundus_224_Final/images")
RUNS_DIR = Path("/path/to/fundus_vlm/runs")
TOKENIZED_DIR = Path("/path/to/tokenized")  # big and regenerable
CONDITIONS = ("no_metadata", "demographics", "device", "demographics_device")
MAX_GPUS = 4  # default GPUs per run; raise with --gpus
MAX_GPUS_ALLOWED = 8
EFFECTIVE_BATCH = 128
EVALS_PER_RUN = 20  # eval/save cadence as a fraction of the run, so it is the same for every train-set size
SMOKE_SAMPLES, SMOKE_STEPS = 512, 20
EVAL_BATCH_CAP = 64  # Qwen3-VL-4B eval at 64 peaks at ~71 GB; training with Liger needs far less

# key: (HF id, LLaMA-Factory template, per-device batch). Grad accumulation is derived so that
# per_device * MAX_GPUS * accumulation == EFFECTIVE_BATCH. Per-device batches are first guesses for
# 224 px inputs on H100 80 GB; adjust after the dry run, the effective batch stays fixed.
MODELS = {
    "gemma3_4b": ("google/gemma-3-4b-it", "gemma3", 16),  # 896 px SigLIP input (4096 patches): OOM at 32 even with Liger
    "medgemma_4b": ("google/medgemma-4b-it", "gemma3", 16),  # 896 px SigLIP input (4096 patches): OOM at 32 even with Liger
    "medgemma15_4b": ("google/medgemma-1.5-4b-it", "gemma3", 16),  # 896 px SigLIP input (4096 patches): OOM at 32 even with Liger
    "qwen3vl_4b": ("Qwen/Qwen3-VL-4B-Instruct", "qwen3_vl_nothink", 32),
    "medmo_4b": ("MBZUAI/MedMO-4B-Next", "qwen3_vl_nothink", 32),
    "qwen3vl_8b": ("Qwen/Qwen3-VL-8B-Instruct", "qwen3_vl_nothink", 16),
    "medmo_8b": ("MBZUAI/MedMO-8B-Next", "qwen3_vl_nothink", 16),
    "qwen35_2b": ("Qwen/Qwen3.5-2B", "qwen3_5_nothink", 64),
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "qwen3_5_nothink", 32),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "qwen3_5_nothink", 16),
}

# Measured on H100 80 GB at the per-device batch above (30-step speed test, Qwen3-VL-4B: 2.97 -> 2.00 s/step
# with both this and length grouping). Models not listed keep gradient checkpointing until smoke-tested.
NO_GRAD_CHECKPOINTING = {"qwen3vl_4b", "medmo_4b", "qwen3vl_8b", "medmo_8b", "gemma3_4b", "medgemma_4b", "medgemma15_4b"}

# Qwen3.5 is on hold: without flash-linear-attention its Gated DeltaNet layers fall back to torch and
# train at half the speed of Qwen3-VL. Still selectable with --models.
DEFAULT_MODELS = [m for m in MODELS if not m.startswith("qwen35")]

# Models whose tokenizer + processor give token-identical data (checked on 2,000 samples) share one
# tokenized cache per condition. MedMO differs from Qwen3-VL despite the shared architecture.
TOKENIZER_GROUP = {
    "gemma3_4b": "gemma3", "medgemma_4b": "gemma3", "medgemma15_4b": "gemma3",
    "qwen3vl_4b": "qwen3_vl", "qwen3vl_8b": "qwen3_vl",
    "medmo_4b": "medmo", "medmo_8b": "medmo",
}

LORA = {"lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05}
LEARNING_RATE = 1.0e-4


def count_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def lr_tag(lr: float) -> str:
    return f"lr{lr:.0e}".replace("e-0", "e-")


def scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.1e}" if value < 1e-2 else f"{value:g}" if value != int(value) else f"{value:.1f}"
    return str(value)


def render(sections: list[tuple[str, list[tuple[str, object, str]]]]) -> str:
    """LLaMA-Factory example style: `### section` headers, one key per line, optional trailing comment."""
    lines = []
    for title, items in sections:
        lines.append(f"### {title}")
        for key, value, comment in items:
            lines.append(f"{key}: {scalar(value)}" + (f"  # {comment}" if comment else ""))
        lines.append("")
    return "\n".join(lines)


def build(model: str, condition: str, args: argparse.Namespace, lr: float, run_tag: str) -> str:
    hf_id, template, per_device = MODELS[model]
    per_device = args.per_device or per_device
    accum, rem = divmod(args.effective_batch, per_device * args.gpus)
    if rem or accum < 1:
        raise SystemExit(f"{model}: per-device batch {per_device} x {args.gpus} GPUs does not divide {args.effective_batch}")

    if args.smoke:
        steps = {"key": ("max_steps", SMOKE_STEPS, "smoke test")}
        interval = SMOKE_STEPS // 2
    else:
        n_train = count_rows(args.data_dir / condition / f"{args.train_set}.jsonl")
        if n_train is None:
            raise SystemExit(f"missing {args.data_dir / condition / args.train_set}.jsonl — run build_lf_dataset.py first")
        steps = {"key": ("num_train_epochs", float(args.epochs), "")}
        interval = max(50, int(n_train * args.epochs) // args.effective_batch // EVALS_PER_RUN)

    dataset = [
        ("dataset", f"fundus_{condition}_{args.train_set}", ""),
        ("dataset_dir", args.data_dir, "holds dataset_info.json (build_lf_dataset.py)"),
        ("media_dir", args.image_root, "image paths in the data are relative to this"),
        ("template", template, ""),
        ("cutoff_len", args.cutoff_len, "multi-image: 9 images x 256 tokens + text" if args.cutoff_len > 1024 else ""),
    ]
    if args.smoke:
        dataset.append(("max_samples", SMOKE_SAMPLES, "smoke test"))
    else:
        # Tokenized once per (tokenizer group, condition) and reused across models, reruns and LR sweeps.
        group = TOKENIZER_GROUP.get(model, model)
        dataset.append(("tokenized_path", args.tokenized_dir / group / f"{condition}_{args.train_set}",
                        "shared by models with identical tokenization"))
    dataset += [("preprocessing_num_workers", 32, ""), ("dataloader_num_workers", 16, "")]

    sections = [
        ("model", [
            ("model_name_or_path", hf_id, ""),
            ("image_max_pixels", 224 * 224, "source images are 224 px; never upsample"),
            ("trust_remote_code", False, "none of the models needs remote code"),
            ("enable_liger_kernel", True, "fused kernels; chunked loss avoids materialising full-vocab logits"),
        ]),
        ("method", [
            ("stage", "sft", ""),
            ("do_train", True, ""),
            ("finetuning_type", "lora", ""),
            ("lora_rank", LORA["lora_rank"], ""),
            ("lora_alpha", LORA["lora_alpha"], ""),
            ("lora_dropout", LORA["lora_dropout"], ""),
            ("lora_target", "all", "all linear layers of the language model"
             + (" and, with the tower unfrozen, of the vision encoder" if args.train_vision else "")),
            ("freeze_vision_tower", not args.train_vision,
             "LoRA on the vision tower too" if args.train_vision else "LoRA on the language model only"),
            ("freeze_multi_modal_projector", not args.train_projector,
             ("train the projector" + ("" if template == "gemma3" else ": LoRA on the visual.merger linears"))
             if args.train_projector else ""),
        ] + ([
            # gemma3's projector has no nn.Linear, so LoRA cannot reach it: train it in full (modules_to_save).
            # Qwen3-VL's projector (visual.merger) is linear layers that lora_target: all already covers.
            ("additional_target", "multi_modal_projector", "projector trained in full"),
        ] if args.train_projector and template == "gemma3" else [])),
        ("dataset", dataset),
        ("output", [
            ("output_dir", args.runs_dir / run_tag / model / condition, ""),
            ("logging_steps", 20, ""),
            ("save_steps", interval, "" if args.smoke else f"{EVALS_PER_RUN} evals/saves per run"),
            ("save_total_limit", None if args.keep_all_checkpoints else 3,
             "keep every checkpoint to choose by clinical F1" if args.keep_all_checkpoints else ""),
            ("plot_loss", True, ""),
            ("overwrite_output_dir", False, "rerun resumes from the last checkpoint"),
            ("save_only_model", False, ""),
            ("report_to", "tensorboard", "choices: [none, wandb, tensorboard, swanlab, mlflow]"),
        ]),
        ("train", [
            ("per_device_train_batch_size", per_device, ""),
            ("gradient_accumulation_steps", accum, f"effective batch {args.effective_batch} on {args.gpus} GPU(s)"),
            ("learning_rate", lr, ""),
            steps["key"],
            ("lr_scheduler_type", "cosine", ""),
            ("warmup_ratio", 0.03, ""),
            ("bf16", True, ""),
            ("train_sampling_strategy", args.sampling,
             "batches of similar length: ~19% less padding compute" if args.sampling == "group_by_length"
             else "uniform random batches (group_by_length puts reports of one length, e.g. all-normal, in one batch)"),
            ("disable_gradient_checkpointing", model in NO_GRAD_CHECKPOINTING and not args.grad_checkpointing,
             "recompute activations: multi-image batches do not fit otherwise" if args.grad_checkpointing
             else "no recompute where activations fit (~20% faster)"),
            ("ddp_timeout", 180000000, ""),
            ("resume_from_checkpoint", None, ""),
            ("seed", 42, ""),
            ("data_seed", 42, ""),
        ]),
        ("eval", [
            ("eval_dataset", f"fundus_{condition}_val_5k", "same fixed 5k val subset for every model"),
            ("per_device_eval_batch_size", min(per_device, EVAL_BATCH_CAP), "eval materialises full logits (no Liger)"),
            ("eval_strategy", "steps", ""),
            ("eval_steps", interval, ""),
            ("load_best_model_at_end", not args.keep_all_checkpoints,
             "eval_loss favours the all-normal template: keep the last step, pick by clinical F1" if args.keep_all_checkpoints
             else "keep the best-by-eval_loss checkpoint, not the last step"),
            ("metric_for_best_model", "eval_loss", ""),
            ("greater_is_better", False, ""),
        ]),
    ]
    header = f"# Generated by vlm_captioning/llamafactory/make_configs.py — model={model} condition={condition}\n"
    return header + render(sections)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                    help="the 4 conditions, or a mix directory written by mix_conditions.py")
    ap.add_argument("--train-set", default="train", help="train | train_ev1")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, nargs="+", default=[LEARNING_RATE])
    ap.add_argument("--per-device", type=int, default=None,
                    help="override the per-device batch (accumulation is recomputed; effective batch is fixed)")
    ap.add_argument("--gpus", type=int, default=MAX_GPUS, choices=range(1, MAX_GPUS_ALLOWED + 1),
                    help="GPUs the run will use; accumulation is derived so the effective batch stays fixed")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_SAMPLES} samples, {SMOKE_STEPS} steps")
    ap.add_argument("--run-tag", default=None, help="default: <train_set>_ep<epochs>_<lr> (or smoke_<lr>)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    ap.add_argument("--tokenized-dir", type=Path, default=TOKENIZED_DIR)
    ap.add_argument("--effective-batch", type=int, default=EFFECTIVE_BATCH)
    ap.add_argument("--train-vision", action="store_true", help="LoRA on the vision tower as well")
    ap.add_argument("--train-projector", action="store_true", help="train the multimodal projector in full")
    ap.add_argument("--keep-all-checkpoints", action="store_true",
                    help="save_total_limit null and no load_best_model_at_end (select checkpoints by clinical F1)")
    ap.add_argument("--sampling", default="group_by_length", choices=["group_by_length", "random"],
                    help="train_sampling_strategy; random matches the HF default used by the earlier runs")
    ap.add_argument("--cutoff-len", type=int, default=1024, help="raise for multi-image samples (256 tokens per gemma3 image)")
    ap.add_argument("--grad-checkpointing", action="store_true", help="recompute activations even for NO_GRAD_CHECKPOINTING models")
    args = ap.parse_args()

    for lr in args.lr:
        default_tag = f"smoke_{lr_tag(lr)}" if args.smoke else f"{args.train_set}_ep{args.epochs:g}_{lr_tag(lr)}"
        run_tag = args.run_tag or default_tag
        out_dir = HERE / "configs" / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            for condition in args.conditions:
                (out_dir / f"{model}__{condition}.yaml").write_text(build(model, condition, args, lr, run_tag))
        print(json.dumps({"run_tag": run_tag, "dir": str(out_dir), "n": len(args.models) * len(args.conditions)}))


if __name__ == "__main__":
    main()
