#!/usr/bin/env python3
"""Generate test-set reports with vLLM, zero-shot or from a LoRA adapter trained by run_train.sh.

Reads the LLaMA-Factory sharegpt jsonl written by build_lf_dataset.py, so the prompt, image and
reference are exactly the ones the fine-tuned models saw. Image preprocessing is each model's own HF
processor default, which is also what LLaMA-Factory applied in training (inputs are 224 px).

    CUDA_VISIBLE_DEVICES=0 python vlm_captioning/llamafactory/predict_vllm.py \
        --model Qwen/Qwen3-VL-4B-Instruct --output <data disk>/predictions/zeroshot/qwen3vl_4b/no_metadata.jsonl

Multi-GPU: one process per GPU with --shard i --num-shards n (see run_predict_vllm.sh). Resume-safe:
ids already in the output file are skipped. --ids restricts to a fixed list (make_exam_subset.py, one
image per exam); --max-images instead takes whole patients from a seeded shuffle. Either way every
model is scored on the same records.

Zero-shot models do not know our report style, so --format-hint appends FORMAT_HINT to the prompt to
ask for the four-sentence paragraph the references use; this keeps BLEU and clinical F1 comparable.
"""

import argparse
import json
import random
from pathlib import Path

DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")
IMAGE_ROOT = Path("/path/to/Clip_Fundus_224_Final/images")
CHUNK = 4096  # requests per llm.chat call; results are flushed to disk after each chunk
# The references are one paragraph of four sentences in this order, median 28 words.
FORMAT_HINT = (
    "Write the report as a single paragraph of four short sentences, in this order, beginning with "
    "\"The optic disc\", \"The macula\", \"The retinal vessels\" and \"The peripheral retina\". "
    "Use concise clinical language, about 30 words in total. Do not add headings, lists, patient "
    "details, dates, an impression or recommendations."
)


def load_records(path: Path, max_images: int | None, seed: int) -> list[dict]:
    records = [json.loads(line) for line in path.open()]
    if max_images is None:
        return records
    by_patient: dict[str, list[dict]] = {}
    for r in records:
        by_patient.setdefault(r["images"][0].split("/")[0], []).append(r)
    patients = sorted(by_patient)
    random.Random(seed).shuffle(patients)
    subset: list[dict] = []
    for p in patients:
        if len(subset) >= max_images:
            break
        subset.extend(by_patient[p])
    return subset


def blank_image_uri(size: int = 224) -> str:
    """A black RGB JPEG as a data URI (image-ablation control; nothing is written to the image root)."""
    import base64, io  # noqa: E401, PLC0415
    from PIL import Image  # noqa: PLC0415
    buf = io.BytesIO()
    Image.new("RGB", (size, size)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def other_patient_images(records: list[dict], seed: int) -> dict[str, list[str]]:
    """Map each record id to the images of a record from a different patient (seeded, deterministic)."""
    patient = lambda r: r["images"][0].split("/")[0]  # noqa: E731
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    out = {}
    for k, i in enumerate(order):
        for step in range(1, len(order)):
            j = order[(k + step) % len(order)]
            if patient(records[j]) != patient(records[i]):
                out[records[i]["id"]] = records[j]["images"]
                break
    return out


def to_chat(record: dict, image_root: Path, format_hint: bool, override: dict | None = None) -> list[dict]:
    user = next(m["content"] for m in record["messages"] if m["role"] == "user").replace("<image>", "").strip()
    if format_hint:
        user = f"{user} {FORMAT_HINT}"
    if override is not None and override.get("blank"):
        urls = [override["blank"]] * len(record["images"])
    elif override is not None:
        urls = [(image_root / p).as_uri() for p in override[record["id"]]]
    else:
        urls = [(image_root / p).as_uri() for p in record["images"]]
    images = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    return [{"role": "user", "content": [*images, {"type": "text", "text": user}]}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local path of the base model")
    ap.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir (omit for zero-shot)")
    ap.add_argument("--condition", default="no_metadata")
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=None, help="file whose first tab-separated column is a record id")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--image-override", choices=["none", "blank", "other_patient"], default="none",
                    help="image-ablation control: replace each image by a black image or by another patient's image")
    ap.add_argument("--format-hint", action="store_true", help="append FORMAT_HINT (for zero-shot runs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=None, help="lower both of these to fit a small memory share")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    args = ap.parse_args()

    records = load_records(args.data_dir / args.condition / f"{args.split}.jsonl", args.max_images, args.seed)
    if args.ids is not None:
        keep = {line.split("\t")[0].strip() for line in args.ids.open() if line.strip()}
        records = [r for r in records if r["id"] in keep]
    override = None
    if args.image_override == "blank":
        override = {"blank": blank_image_uri()}
    elif args.image_override == "other_patient":
        override = other_patient_images(records, args.seed)  # built before sharding so shards agree
    records = records[args.shard::args.num_shards]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.open() if line.strip()}
    todo = [r for r in records if r["id"] not in done]
    print(f"shard {args.shard}/{args.num_shards}: {len(records)} records, {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams  # noqa: PLC0415 - keep --help fast
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    lora_kwargs = {}
    if args.adapter is not None:
        rank = json.loads((args.adapter / "adapter_config.json").read_text())["r"]
        lora_kwargs = {"enable_lora": True, "max_lora_rank": rank}
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": max(len(r["images"]) for r in todo)},  # >1 for multi-image exams
        allowed_local_media_path=str(args.image_root),
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        **{k: v for k, v in (("max_num_seqs", args.max_num_seqs), ("max_num_batched_tokens", args.max_num_batched_tokens))
           if v is not None},
        **lora_kwargs,
    )
    lora = LoRARequest("adapter", 1, str(args.adapter)) if args.adapter is not None else None
    # Greedy, so outputs do not depend on sampling seed; same settings for every model.
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    with args.output.open("a") as out:
        for start in range(0, len(todo), CHUNK):
            chunk = todo[start:start + CHUNK]
            results = llm.chat([to_chat(r, args.image_root, args.format_hint, override) for r in chunk], params,
                               lora_request=lora, use_tqdm=True)
            for r, res in zip(chunk, results):
                gen = res.outputs[0]
                out.write(json.dumps({
                    "id": r["id"],
                    "image": r["images"][0],
                    "image_override": args.image_override,
                    "n_images": len(r["images"]),
                    "prediction": gen.text.strip(),
                    "reference": next(m["content"] for m in r["messages"] if m["role"] == "assistant"),
                    "finish_reason": gen.finish_reason,
                    "n_tokens": len(gen.token_ids),
                }) + "\n")
            out.flush()
            print(f"shard {args.shard}: {start + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
