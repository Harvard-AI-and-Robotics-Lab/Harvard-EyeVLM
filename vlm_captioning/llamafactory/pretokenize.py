#!/usr/bin/env python3
"""Tokenize the datasets of one or more training configs ahead of time, on CPU only.

Each config's train + eval data is preprocessed exactly as `llamafactory-cli train` would and saved to
its `tokenized_path`; training then loads it from disk instead of re-tokenizing. Run it once per
(model, condition) before launching the grid:

    python vlm_captioning/llamafactory/pretokenize.py configs/train_ep1_lr1e-4/*.yaml --workers 96

Configs whose tokenized_path already exists are skipped. One thread per worker: the multimodal
processors use torch ops, and N workers x all-cores threads thrashes the box.
"""

import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer  # noqa: E402
from llamafactory.hparams import get_train_args  # noqa: E402
from llamafactory.model import load_tokenizer  # noqa: E402


def pretokenize(config: Path, workers: int) -> None:
    args = yaml.safe_load(config.read_text())
    out = Path(args["tokenized_path"])
    if out.exists():
        print(f"[skip] {config.name}: {out} exists", flush=True)
        return
    # Only the data pipeline runs here: no GPU, so no bf16; workers only change speed, not the result.
    args.update(bf16=False, preprocessing_num_workers=workers, report_to="none")
    model_args, data_args, training_args, _, _ = get_train_args(args)
    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    start = time.time()
    get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    print(f"[done] {config.name} -> {out} ({(time.time() - start) / 60:.1f} min)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    for config in args.configs:
        pretokenize(config, args.workers)


if __name__ == "__main__":
    main()
