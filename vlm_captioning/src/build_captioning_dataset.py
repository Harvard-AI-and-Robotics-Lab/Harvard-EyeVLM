#!/usr/bin/env python3
"""Stage B: assemble patient-level train/val/test JSON shards for one cell.

Reads the pre-generated per-image caption table (`captions.jsonl` from Stage A,
`generate_captions.py`) and emits the training shards for a single
(format, metadata) cell. No LLM runs here — the assistant caption for an image
is the SAME generated caption regardless of format or metadata; only the
user-side prompt (opener + metadata context) changes per cell. This is what
makes the 12-cell grid cheap: generate captions once, reuse everywhere.

Caption source is always `llm` (with a flagged rule fallback for the small
fraction of images whose LLM caption failed validation in Stage A).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import csv

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caption_text import build_prompt_context  # noqa: E402
from caption_utils import (  # noqa: E402
    DEFAULT_PATIENT_COLUMN,
    DEFAULT_SEED,
    KEY_COL,
    METADATA_DIRS,
    OPENER_STYLES,
    _clean,
    load_keep_paths,
)

METADATA_CHOICES = tuple(METADATA_DIRS)

DEFAULT_ALL_PATH = Path(
    "/path/to/data_root/Clip_Fundus/"
    "Clip_Fundus_224_Final/annotations/all.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "captioning_dataset_fundus_70_15_15"
DEFAULT_PREFIX = "clip_fundus_natural_captions"
DEFAULT_CHUNK_SIZE = 200_000
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VAL_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15
SPLITS = ("train", "val", "test")
FORMATS = ("llava", "medgemma", "qwen")
CAPTION_SET = "llm"  # source is always llm now

HUMAN_INSTRUCTION = (
    "Create a comprehensive report based on fundus imaging. Provide a detailed "
    "evaluation of the optic disc, macula, retinal vessels, and peripheral retina."
)


def format_count(count: int) -> str:
    if count % 1000 == 0:
        return f"{count / 1000:.1f}k"
    return f"{count / 1000:.3f}k"


def chunk_path(output_dir: Path, split: str, prefix: str, start: int, end: int) -> Path:
    name = f"{prefix}_{split}_{format_count(start)}_{format_count(end)}.json"
    return output_dir / split / name


def dataset_output_dir(output_root: Path, output_format: str, metadata: str) -> Path:
    # No per-source subfolder: captions are always LLM-generated now, so the old
    # trailing `/llm` level is dropped -> {format}/{metadata}/{train,val,test}/.
    return output_root / output_format / METADATA_DIRS[metadata]


def write_chunk(records: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=4, ensure_ascii=False)
        f.write("\n")


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    existing: list[Path] = []
    for split in SPLITS:
        split_dir = output_dir / split
        if split_dir.exists():
            existing.extend(sorted(split_dir.glob("*.json")))
    if existing and not overwrite:
        preview = "\n".join(str(p) for p in existing[:5])
        more = f"\n... and {len(existing) - 5} more" if len(existing) > 5 else ""
        raise SystemExit(
            "Existing JSON shards found in the target output directory. "
            "Rerun with --overwrite to replace them.\n"
            f"{preview}{more}"
        )
    if overwrite:
        for p in existing:
            p.unlink()
        manifest = output_dir / "split_manifest.json"
        if manifest.exists():
            manifest.unlink()
    for split in SPLITS:
        (output_dir / split).mkdir(parents=True, exist_ok=True)


def progress(iterable, total: int | None, desc: str):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit="rows")


def load_captions(captions_path: Path) -> dict[str, dict[str, object]]:
    """image_path -> {caption, fallback_reason, used_llm}. Only non-empty captions."""
    captions: dict[str, dict[str, object]] = {}
    with captions_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cap = rec.get("caption") or ""
            if not cap:
                continue
            captions[rec["image_path"]] = {
                "caption": cap,
                "fallback_reason": rec.get("fallback_reason", ""),
                "used_llm": bool(rec.get("used_llm", not rec.get("fallback_reason"))),
            }
    return captions


def patient_id(row: dict[str, str], row_index: int, patient_column: str) -> str:
    return _clean(row.get(patient_column, "")) or f"__row_{row_index}"


def image_id(row: dict[str, str], row_index: int) -> str:
    image_path = _clean(row.get(KEY_COL, ""))
    image_name = _clean(row.get("image_name", "")) or Path(image_path).name
    if image_name.lower().endswith(".jpg"):
        return image_name[:-4]
    return image_name or f"row_{row_index}"


def image_value(row: dict[str, str]) -> str:
    image_path = _clean(row.get(KEY_COL, ""))
    image_name = _clean(row.get("image_name", ""))
    return image_name or image_path


def make_record(
    row: dict[str, str],
    row_index: int,
    metadata: str,
    output_format: str,
    opener_style: str,
    caption: str,
    caption_source: str,
    llm_fallback_reason: str = "",
) -> dict[str, object] | None:
    image = image_value(row)
    if not image or not caption:
        return None

    sample_id = image_id(row, row_index)
    prompt_context = build_prompt_context(row, metadata=metadata, opener_style=opener_style)
    instruction = prompt_context + " " + HUMAN_INSTRUCTION

    if output_format == "medgemma":
        record: dict[str, object] = {
            "id": sample_id,
            "caption_source": caption_source,
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "path": image},
                    {"type": "text", "text": instruction},
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": caption}]},
            ],
        }
        if llm_fallback_reason:
            record["llm_fallback_reason"] = llm_fallback_reason
        return record

    if output_format not in {"llava", "qwen"}:
        raise ValueError(f"Unsupported --format: {output_format}")

    record = {
        "id": sample_id,
        "image": image,
        "caption_source": caption_source,
        "conversations": [
            {"from": "human", "value": instruction + "\n<image>"},
            {"from": "gpt", "value": caption},
        ],
    }
    if llm_fallback_reason:
        record["llm_fallback_reason"] = llm_fallback_reason
    return record


def iter_rows(all_path: Path, total: int | None, desc: str):
    with all_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row_index, row in progress(enumerate(reader), total, desc):
            yield row_index, row


def count_csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8-sig") as f:
        next(f, None)
        return sum(1 for _ in f)


def validate_split_fractions(train_f: float, val_f: float, test_f: float) -> None:
    for name, frac in (("train", train_f), ("val", val_f), ("test", test_f)):
        if frac < 0.0:
            raise ValueError(f"--{name}-fraction must be non-negative")
    if abs(train_f + val_f + test_f - 1.0) > 1e-6:
        raise ValueError("--train/--val/--test-fraction must sum to 1.0")


def parse_only_splits(raw: str) -> set[str] | None:
    if not raw.strip():
        return None
    values = [v.strip() for chunk in raw.split(",") for v in chunk.split() if v.strip()]
    invalid = [v for v in values if v not in SPLITS]
    if invalid:
        raise ValueError(f"--only-splits contains invalid split(s): {', '.join(invalid)}")
    return set(values)


def choose_split_patients(patient_ids: list[str], train_f: float, val_f: float, test_f: float, seed: int) -> dict[str, set[str]]:
    validate_split_fractions(train_f, val_f, test_f)
    shuffled = patient_ids[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_val = round(n * val_f)
    n_test = round(n * test_f)
    if n_val + n_test > n:
        n_test = max(0, n - n_val)
    n_train = n - n_val - n_test
    return {
        "val": set(shuffled[:n_val]),
        "test": set(shuffled[n_val:n_val + n_test]),
        "train": set(shuffled[n_val + n_test:n_val + n_test + n_train]),
    }


def write_manifest(output_dir: Path, args, stats: Counter, patient_count: int,
                   split_patient_counts: dict[str, int], files: dict[str, list[Path]],
                   captions_path: Path) -> None:
    captions_manifest = {}
    sidecar = captions_path.parent / "captions_manifest.json"
    if sidecar.exists():
        try:
            captions_manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            captions_manifest = {}
    manifest = {
        "all_path": str(args.all_path),
        "captions_path": str(captions_path),
        "caption_source": CAPTION_SET,
        "metadata": args.metadata,
        "metadata_dir": METADATA_DIRS[args.metadata],
        "format": args.format,
        "output_root": str(args.output_dir),
        "opener_style": args.opener_style,
        "patient_column": args.patient_column,
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction,
        "only_splits": args.only_splits,
        "chunk_size": args.chunk_size,
        "patient_level_split": True,
        "total_patients": patient_count,
        "split_patients": split_patient_counts,
        "llm_model": captions_manifest.get("llm_model", ""),
        "llm_prompt_mode": captions_manifest.get("prompt_mode", ""),
        "llm_fallback_records": stats["rule_fallback"],
        "records": dict(stats),
        "files": {split: [str(p) for p in paths] for split, paths in files.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all-path", type=Path, default=DEFAULT_ALL_PATH)
    p.add_argument("--captions", type=Path, required=True, help="captions.jsonl from Stage A.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--prefix", default=DEFAULT_PREFIX)
    p.add_argument("--format", choices=FORMATS, default="qwen")
    p.add_argument("--metadata", choices=METADATA_CHOICES, default="neither")
    p.add_argument("--opener-style", choices=OPENER_STYLES, default="varied")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--keep-paths", type=Path, default=None,
                   help="Optional extra image_path allow-list (intersected with captions).")
    p.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    p.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    p.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--patient-column", default=DEFAULT_PATIENT_COLUMN)
    p.add_argument("--only-splits", default="", help="Optional split filter, e.g. 'val,test'.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    validate_split_fractions(args.train_fraction, args.val_fraction, args.test_fraction)
    only_splits = parse_only_splits(args.only_splits)

    captions = load_captions(args.captions)
    if not captions:
        raise SystemExit(f"No usable captions in {args.captions}")
    extra_keep = load_keep_paths(args.keep_paths) if args.keep_paths else None
    captionable = set(captions)
    if extra_keep is not None:
        captionable &= extra_keep
    print(f"Captions loaded: {len(captions):,}  (captionable after keep-paths: {len(captionable):,})")

    output_dir = dataset_output_dir(args.output_dir, args.format, args.metadata)
    prepare_output_dir(output_dir, args.overwrite)

    total_rows = count_csv_rows(args.all_path)

    # Pass 1: collect captionable patients (for a deterministic patient-level split
    # that is identical across every format x metadata cell).
    patients: set[str] = set()
    for row_index, row in iter_rows(args.all_path, total_rows, "Collecting patients"):
        ip = _clean(row.get(KEY_COL, ""))
        if ip in captionable:
            patients.add(patient_id(row, row_index, args.patient_column))
    if not patients:
        raise SystemExit("No captionable rows matched all.csv; check --captions / --all-path")
    patient_ids = sorted(patients)
    split_patients = choose_split_patients(
        patient_ids, args.train_fraction, args.val_fraction, args.test_fraction, args.seed
    )

    def split_for_row(row_index: int, row: dict[str, str]) -> str:
        pid = patient_id(row, row_index, args.patient_column)
        if pid in split_patients["val"]:
            return "val"
        if pid in split_patients["test"]:
            return "test"
        return "train"

    # Pass 2: write records.
    buffers: dict[str, list[dict[str, object]]] = {s: [] for s in SPLITS}
    starts = {s: 0 for s in SPLITS}
    stats: Counter = Counter()
    files: dict[str, list[Path]] = {s: [] for s in SPLITS}

    def append_record(split: str, record: dict[str, object]) -> None:
        buffers[split].append(record)
        stats[split] += 1
        if len(buffers[split]) == args.chunk_size:
            out = chunk_path(output_dir, split, args.prefix, starts[split], stats[split])
            write_chunk(buffers[split], out)
            files[split].append(out)
            buffers[split] = []
            starts[split] = stats[split]

    for row_index, row in iter_rows(args.all_path, total_rows, "Writing train/val/test"):
        ip = _clean(row.get(KEY_COL, ""))
        if ip not in captionable:
            continue
        split = split_for_row(row_index, row)
        if only_splits is not None and split not in only_splits:
            continue
        entry = captions[ip]
        used_llm = entry["used_llm"]
        record = make_record(
            row, row_index, args.metadata, args.format, args.opener_style,
            str(entry["caption"]),
            "llm" if used_llm else "rule_fallback",
            str(entry["fallback_reason"]),
        )
        if record is None:
            stats["skipped"] += 1
            continue
        stats["llm" if used_llm else "rule_fallback"] += 1
        append_record(split, record)

    for split in SPLITS:
        if buffers[split]:
            out = chunk_path(output_dir, split, args.prefix, starts[split], stats[split])
            write_chunk(buffers[split], out)
            files[split].append(out)

    split_patient_counts = {s: len(split_patients[s]) for s in SPLITS}
    write_manifest(output_dir, args, stats, len(patient_ids), split_patient_counts, files, args.captions)

    print(f"Patients: {len(patient_ids)} total, "
          f"{split_patient_counts['train']} train, {split_patient_counts['val']} val, {split_patient_counts['test']} test")
    print(f"Records:  {stats['train']} train, {stats['val']} val, {stats['test']} test, {stats['skipped']} skipped")
    print(f"Sources:  {stats['llm']} llm, {stats['rule_fallback']} rule_fallback")
    print(f"Format: {args.format}  Metadata: {METADATA_DIRS[args.metadata]}  Opener: {args.opener_style}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
