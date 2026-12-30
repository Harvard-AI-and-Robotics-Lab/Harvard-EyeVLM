#!/usr/bin/env python3
"""Convert the prebuilt captioning cells into LLaMA-Factory sharegpt JSONL.

Source: the Stage-3 `qwen` shards (`captioning_dataset_fundus_70_15_15_llama-3.1-8b/qwen/<condition>/{train,val,test}/*.json`).
LLaMA-Factory applies each model's own chat template, so one source format serves every model; the
`medgemma`/`llava` shards are not needed. The patient-level 70/15/15 split is kept exactly as built.

Per condition (no_metadata, demographics, device, demographics_device) this writes
    <out>/<condition>/{train,val,val_5k,test}.jsonl
    <out>/<condition>/train_ev1.jsonl          # at most one image per eye-visit (optional training set)
and once, shared by all conditions:
    <out>/manifest_{train,val,test}.csv        # id, patient, visit date, eye, device token, caption_source
    <out>/dataset_info.json                    # LLaMA-Factory dataset registry (point `dataset_dir` here)

With --caption-overrides (regenerated captions from generate_captions.py), passing captions replace the
Stage-3 ones (caption_source=llm_v2); rule_fallback rows and rows with no passing caption are dropped
from train/val and kept, flagged, in test.

Every condition file has the same rows in the same order; only the user prompt differs. The val_5k and
train_ev1 subsets pick the same ids in every condition. Image paths are stored relative to IMAGE_ROOT
(`PM000001/<file>.jpg`); set `media_dir: IMAGE_ROOT` in the training YAML.

The output holds patient identifiers and demographics: write it outside the git repo.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_SRC = Path(
    "/path/to/Harvard-Eye-Foundation-Models/vlm_captioning/"
    "captioning_dataset_fundus_70_15_15_llama-3.1-8b/qwen"
)
DEFAULT_IMAGE_ROOT = Path("/path/to/Clip_Fundus_224_Final/images")
DEFAULT_OUT = Path("/path/to/fundus_vlm/data/lf_70_15_15")  # private (700) dir on the data disk
CONDITIONS = ("no_metadata", "demographics", "device", "demographics_device")
SPLITS = ("train", "val", "test")
VAL_SUBSET = 5000
SEED = 42
IMAGE_TAG = "<image>"
EYE_RE = re.compile(r"\b(left|right) eye\b", re.IGNORECASE)
NO_VALID_CAPTION = "no_valid_caption"
# Rows never used for training or checkpoint selection: template captions and failed regenerations.
DROP_FROM_TRAINING = {"rule_fallback", NO_VALID_CAPTION}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def shard_start(path: str) -> float:
    return float(re.search(r"_(\d+(?:\.\d+)?)k_", os.path.basename(path)).group(1))


def load_split(src: Path, condition: str, split: str) -> list[dict]:
    files = sorted(glob.glob(str(src / condition / split / "*.json")), key=shard_start)
    if not files:
        raise SystemExit(f"no shards under {src / condition / split}")
    records: list[dict] = []
    for f in files:
        records.extend(json.load(open(f)))
    return records


def load_caption_overrides(paths: list[Path]) -> dict[str, str]:
    """image stem -> regenerated caption ("" = no caption passed validation). Last record wins."""
    overrides: dict[str, str] = {}
    for path in paths:
        files = sorted(path.glob("captions_shard_*.jsonl")) if path.is_dir() else [path]
        for f in files:
            for line in open(f):
                d = json.loads(line)
                overrides[Path(d["image_path"]).stem] = d["caption"] if d.get("used_llm") else ""
    return overrides


def apply_overrides(records: list[dict], overrides: dict[str, str], split: str) -> list[dict]:
    """Swap in regenerated captions. Rows without a validated LLM caption leave train/val; in test they
    stay (for note-based clinical metrics) with their caption_source flagging the reference as unusable
    for text-overlap metrics."""
    kept = []
    for r in records:
        if r["id"] in overrides:
            caption = overrides[r["id"]]
            if caption:
                r["conversations"][1]["value"] = caption
                r["caption_source"] = "llm_v2"
            else:
                r["caption_source"] = NO_VALID_CAPTION
        if split == "test" or r.get("caption_source") not in DROP_FROM_TRAINING:
            kept.append(r)
    return kept


def image_relpath(record: dict) -> str:
    # Stage-3 records store a bare filename; images live in per-patient folders.
    name = record["image"]
    return f"{name.split('_', 1)[0]}/{name}"


def to_lf(record: dict, image: str) -> dict:
    human, gpt = record["conversations"]
    assert human["from"] == "human" and gpt["from"] == "gpt", record["id"]
    # Put the image first for every model (the source appends it after the text).
    prompt = human["value"].replace(IMAGE_TAG, "").strip()
    return {
        "id": record["id"],
        "messages": [
            {"role": "user", "content": f"{IMAGE_TAG}{prompt}"},
            {"role": "assistant", "content": gpt["value"].strip()},
        ],
        "images": [image],
    }


def manifest_row(record: dict) -> dict:
    patient, visit_date, rest = record["id"].split("_", 2)
    eye = EYE_RE.search(record["conversations"][0]["value"])
    return {
        "id": record["id"],
        "patient": patient,
        "visit_date": visit_date,
        "eye": eye.group(1).lower() if eye else "",
        "device_token": rest.rsplit("_", 1)[0],
        "caption_source": record.get("caption_source", ""),
    }


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def check_images(image_root: Path, relpaths: list[str], workers: int) -> list[str]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        exists = list(pool.map(lambda p: os.path.isfile(image_root / p), relpaths, chunksize=2000))
    return [p for p, ok in zip(relpaths, exists) if not ok]


def pick_one_per_eye_visit(manifest: list[dict], rng: random.Random) -> set[str]:
    groups: dict[tuple, list[str]] = defaultdict(list)
    for row in manifest:
        # Rows without a parsable eye stay their own group rather than being merged across eyes.
        key = (row["patient"], row["visit_date"], row["eye"] or row["id"])
        groups[key].append(row["id"])
    return {rng.choice(ids) for ids in groups.values()}


def dataset_info(out: Path) -> dict:
    entry = {
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
    }
    info = {}
    for condition in CONDITIONS:
        for name in ("train", "train_ev1", "val", "val_5k", "test"):
            info[f"fundus_{condition}_{name}"] = {"file_name": str(out / condition / f"{name}.jsonl"), **entry}
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=32, help="threads for the image-existence check")
    ap.add_argument("--skip-image-check", action="store_true")
    ap.add_argument("--caption-overrides", type=Path, nargs="*", default=[],
                    help="regenerated caption shards (dirs of captions_shard_*.jsonl or files) from "
                         "generate_captions.py; replace the Stage-3 captions for those images")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[2]
    if repo in args.out.resolve().parents:
        raise SystemExit(f"--out {args.out} is inside the git repo; it holds patient data — write it elsewhere")
    args.out.mkdir(parents=True, exist_ok=True)

    reference: dict[str, list[str]] = {}  # split -> ids, from the first condition
    images: dict[str, list[str]] = {}
    keep_val: set[str] = set()
    keep_ev1: set[str] = set()
    overrides = load_caption_overrides(args.caption_overrides)
    summary: dict = {"src": str(args.src), "image_root": str(args.image_root), "seed": args.seed,
                     "caption_overrides": [str(p) for p in args.caption_overrides],
                     "overrides": {"total": len(overrides), "no_valid_caption": sum(not c for c in overrides.values())},
                     "splits": {}}

    for ci, condition in enumerate(args.conditions):
        (args.out / condition).mkdir(exist_ok=True)
        for split in SPLITS:
            records = apply_overrides(load_split(args.src, condition, split), overrides, split)
            ids = [r["id"] for r in records]
            if ci == 0:
                reference[split] = ids
                images[split] = [image_relpath(r) for r in records]
                manifest = [manifest_row(r) for r in records]
                with open(args.out / f"manifest_{split}.csv", "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
                    writer.writeheader()
                    writer.writerows(manifest)
                if not args.skip_image_check:
                    missing = check_images(args.image_root, images[split], args.workers)
                    log(f"[{split}] images missing under {args.image_root}: {len(missing)}")
                    if missing:
                        (args.out / f"missing_images_{split}.txt").write_text("\n".join(missing) + "\n")
                        raise SystemExit(f"{len(missing)} {split} images missing; see missing_images_{split}.txt")
                rng = random.Random(f"{args.seed}-{split}")
                if split == "val":
                    keep_val = set(rng.sample(ids, VAL_SUBSET))
                if split == "train":
                    keep_ev1 = pick_one_per_eye_visit(manifest, rng)
                summary["splits"][split] = {
                    "images": len(ids),
                    "patients": len({m["patient"] for m in manifest}),
                    "eye_visits": len({(m["patient"], m["visit_date"], m["eye"] or m["id"]) for m in manifest}),
                    "caption_source": dict(Counter(m["caption_source"] for m in manifest)),
                }
            elif ids != reference[split]:
                raise SystemExit(f"{condition}/{split}: ids or order differ from {args.conditions[0]}")

            rows = [to_lf(r, img) for r, img in zip(records, images[split])]
            n = write_jsonl(args.out / condition / f"{split}.jsonl", rows)
            if split == "val":
                write_jsonl(args.out / condition / "val_5k.jsonl", (r for r in rows if r["id"] in keep_val))
            if split == "train":
                n_ev1 = write_jsonl(args.out / condition / "train_ev1.jsonl", (r for r in rows if r["id"] in keep_ev1))
                summary["splits"]["train"]["train_ev1_images"] = n_ev1
            log(f"[{condition}/{split}] wrote {n} rows")

    (args.out / "dataset_info.json").write_text(json.dumps(dataset_info(args.out), indent=2) + "\n")
    (args.out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
