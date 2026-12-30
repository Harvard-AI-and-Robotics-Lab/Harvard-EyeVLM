#!/usr/bin/env python3
"""Orchestrator: run color + CLIP labelers and merge into one CSV.

End-to-end flow:
  0. (optional) --sample-size N --seed S
                            -> cache/sampled.csv  (random subset of all.csv)
  1. Run label_color.py     -> cache/color_labels.csv
  2. Run label_fundus_clip  -> cache/fundus_clip_scores.csv  (resume-safe)
  3. Left-join on image_path -> cache/image_labels.csv

Final CSV has one row per input image_path with columns:
  image_path, is_color, color_source, color_delta_max,
  p_fundus, p_external, is_fundus

The fundus stage is resume-safe so the run can be interrupted; re-running
this script picks up where it left off (color stage is fast so it always
re-runs unless --skip-color). With --sample-size set, the random sample is
written once and reused on subsequent runs (delete sampled.csv to re-sample).
"""
from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE = SCRIPT_DIR / "cache"
DEFAULT_ALL_CSV = Path(
    "/path/to/data_root/Clip_Fundus/"
    "Clip_Fundus_224_Final/annotations/all.csv"
)
DEFAULT_IMG_ROOT = Path(
    "/path/to/Clip_Fundus_224_Final"
)
DEFAULT_STRIP = "Clip_Fundus/"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all-path", type=Path, default=DEFAULT_ALL_CSV)
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMG_ROOT)
    p.add_argument("--strip-prefix", default=DEFAULT_STRIP)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--threshold", type=float, default=0.90,
                   help="is_fundus threshold for CLIP stage (default 0.90).")
    p.add_argument("--batch-size", type=int, default=256, help="CLIP batch size.")
    p.add_argument("--pixel-threshold", type=float, default=4.0,
                   help="Color stage pixel-heuristic threshold.")
    p.add_argument("--max-rows", type=int, default=None,
                   help="Cap input rows (smoke; sequential). Applied to BOTH stages.")
    p.add_argument("--sample-size", type=int, default=None,
                   help="Random-sample N rows from --all-path (with --seed), write "
                        "<cache-dir>/sampled.csv, and run both stages on that. "
                        "Reuses the sampled file if it already exists.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for --sample-size (default 42).")
    p.add_argument("--skip-color", action="store_true",
                   help="Skip color stage; expect color_labels.csv to already exist.")
    p.add_argument("--skip-fundus", action="store_true",
                   help="Skip CLIP stage; expect fundus_clip_scores.csv to already exist.")
    p.add_argument("--device", default="auto", help="CLIP device: auto/cuda/cpu/cuda:N.")
    p.add_argument("--workers", type=int, default=0, help="Color pixel-branch workers.")
    return p.parse_args()


def _run(label: str, cmd: list[str]) -> None:
    print(f"\n[orchestrator] === {label} ===")
    print(f"[orchestrator] cmd: {' '.join(cmd)}")
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(f"[orchestrator] {label} failed with rc={rc}")


def _maybe_sample(all_path: Path, sample_size: int | None, seed: int, cache: Path) -> Path:
    """Return the CSV path to feed both labelers.

    If --sample-size is unset, return the original all_path. Otherwise produce
    (or reuse) <cache>/sampled.csv with all columns preserved.
    """
    if sample_size is None:
        return all_path
    cache.mkdir(parents=True, exist_ok=True)
    sampled = cache / "sampled.csv"
    if sampled.exists():
        with sampled.open(encoding="utf-8", newline="") as f:
            existing_rows = sum(1 for _ in f) - 1
        if existing_rows == sample_size:
            print(f"[orchestrator] reusing existing sample: {sampled} ({existing_rows} rows)")
        else:
            print(
                f"[orchestrator] WARNING: existing {sampled} has {existing_rows} rows but "
                f"--sample-size={sample_size}. Using existing file; delete it to force re-sampling."
            )
        return sampled

    print(f"[orchestrator] sampling {sample_size} rows from {all_path} with seed {seed}...")
    with all_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise SystemExit(f"--all-path has no columns: {all_path}")
        rows = list(reader)
    if sample_size > len(rows):
        raise SystemExit(
            f"--sample-size {sample_size} exceeds dataset size {len(rows)}"
        )
    random.Random(seed).shuffle(rows)
    rows = rows[:sample_size]
    with sampled.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[orchestrator] wrote sampled CSV: {sampled} ({len(rows)} rows)")
    return sampled


def _read_csv_dict(path: Path, key_col: str = "image_path") -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row.get(key_col) or "").strip()
            if key:
                out[key] = row
    return out


def main() -> None:
    args = parse_args()
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)

    color_csv = cache / "color_labels.csv"
    fundus_csv = cache / "fundus_clip_scores.csv"
    final_csv = cache / "image_labels.csv"

    # Stage 0: optional random subsample. When unused, source_csv == args.all_path.
    source_csv = _maybe_sample(args.all_path, args.sample_size, args.seed, cache)

    python = sys.executable

    # Stage 1: color labels.
    if args.skip_color:
        print(f"[orchestrator] skipping color stage; using existing {color_csv}")
        if not color_csv.exists():
            raise SystemExit(f"--skip-color set but {color_csv} does not exist")
    else:
        cmd = [
            python, str(SCRIPT_DIR / "label_color.py"),
            "--all-path", str(source_csv),
            "--image-root", str(args.image_root),
            "--strip-prefix", args.strip_prefix,
            "--output", str(color_csv),
            "--pixel-threshold", str(args.pixel_threshold),
            "--workers", str(args.workers),
        ]
        if args.max_rows is not None:
            cmd += ["--max-rows", str(args.max_rows)]
        _run("color labeler", cmd)

    # Stage 2: CLIP fundus labels.
    if args.skip_fundus:
        print(f"[orchestrator] skipping fundus stage; using existing {fundus_csv}")
        if not fundus_csv.exists():
            raise SystemExit(f"--skip-fundus set but {fundus_csv} does not exist")
    else:
        cmd = [
            python, str(SCRIPT_DIR / "label_fundus_clip.py"),
            "--input-csv", str(source_csv),
            "--image-root", str(args.image_root),
            "--strip-prefix", args.strip_prefix,
            "--output", str(fundus_csv),
            "--threshold", str(args.threshold),
            "--batch-size", str(args.batch_size),
            "--device", args.device,
        ]
        if args.max_rows is not None:
            cmd += ["--max-images", str(args.max_rows)]
        _run("CLIP fundus labeler", cmd)

    # Stage 3: merge.
    print(f"\n[orchestrator] === merge ===")
    color_rows = _read_csv_dict(color_csv)
    fundus_rows = _read_csv_dict(fundus_csv)
    print(f"[orchestrator] color rows : {len(color_rows):,}")
    print(f"[orchestrator] fundus rows: {len(fundus_rows):,}")

    # Stable order: follow color_rows insertion order (matches all.csv order).
    all_keys = list(color_rows.keys())
    for k in fundus_rows.keys():
        if k not in color_rows:
            all_keys.append(k)

    n_color = 0
    n_fundus = 0
    n_color_fundus = 0
    n_bw_fundus = 0
    n_external = 0
    n_missing_color = 0
    n_missing_fundus = 0

    with final_csv.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow([
            "image_path", "is_color", "color_source", "color_delta_max",
            "p_fundus", "p_external", "is_fundus",
        ])
        for ipp in all_keys:
            c = color_rows.get(ipp, {})
            f = fundus_rows.get(ipp, {})
            is_color_str = c.get("is_color", "")
            color_source = c.get("color_source", "")
            color_delta = c.get("color_delta_max", "")
            p_fundus = f.get("p_fundus", "")
            p_external = f.get("p_external", "")
            is_fundus_str = f.get("is_fundus", "")

            if not c:
                n_missing_color += 1
            if not f:
                n_missing_fundus += 1

            is_color = is_color_str.lower() == "true"
            is_fundus = is_fundus_str.lower() == "true"
            if is_color:
                n_color += 1
            if is_fundus:
                n_fundus += 1
                if is_color:
                    n_color_fundus += 1
                else:
                    n_bw_fundus += 1
            else:
                if f:
                    n_external += 1

            writer.writerow([
                ipp, is_color_str, color_source, color_delta,
                p_fundus, p_external, is_fundus_str,
            ])

    total = len(all_keys)
    print(
        "\n[orchestrator] === summary ===\n"
        f"  output                       : {final_csv}\n"
        f"  total rows                   : {total:,}\n"
        f"  is_color=True                : {n_color:,}\n"
        f"  is_fundus=True               : {n_fundus:,}\n"
        f"    of which color             : {n_color_fundus:,}\n"
        f"    of which B&W               : {n_bw_fundus:,}\n"
        f"  is_fundus=False (external)   : {n_external:,}\n"
        f"  rows missing color label     : {n_missing_color:,}\n"
        f"  rows missing fundus label    : {n_missing_fundus:,}"
    )


if __name__ == "__main__":
    main()
