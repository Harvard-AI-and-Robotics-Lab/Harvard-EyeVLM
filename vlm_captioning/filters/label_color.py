#!/usr/bin/env python3
"""Label every row of all.csv as color vs B&W.

Rule (ported verbatim from fundus_generation/scripts/fundus_color_image_ids.py):
  1. DICOM_ImplementationSpecifics1 == "COLOR" -> color  (source="specs")
     anything else non-empty here                -> B&W
  2. else DICOM_SamplesPerPixel in {3, 3.0}      -> color  (source="spp")
     SamplesPerPixel in {1, 1.0}                 -> B&W
  3. else open JPEG, compute
     delta_max = max(mean|R-G|, mean|G-B|, mean|R-B|)
     keep as color iff delta_max >= --pixel-threshold (default 4.0)
                                                  -> color (source="pixel")

This emits one row
per input row of all.csv. Downstream filters can join on image_path.

Output columns: image_path, is_color, color_source, color_delta_max.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caption_utils import KEY_COL  # noqa: E402

COLOR_SPECS_COL = "DICOM_ImplementationSpecifics1"
SPP_COL = "DICOM_SamplesPerPixel"

MISSING = {"", "nan", "na", "n/a", "none", "null"}
DEFAULT_ALL_CSV = Path(
    "/path/to/data_root/Clip_Fundus/"
    "Clip_Fundus_224_Final/annotations/all.csv"
)
DEFAULT_IMG_ROOT = Path(
    "/path/to/Clip_Fundus_224_Final"
)
DEFAULT_STRIP = "Clip_Fundus/"
DEFAULT_OUTPUT = SCRIPT_DIR / "cache" / "color_labels.csv"
DEFAULT_PIXEL_THRESHOLD = 4.0
DEFAULT_REPORT_EVERY = 100_000


def _clean(s: str) -> str:
    return str(s).strip()


def _is_missing(v: str) -> bool:
    return _clean(v).lower() in MISSING


def _is_color_specs(v: str) -> bool:
    return _clean(v).upper() == "COLOR"


def _is_color_spp(v: str) -> bool:
    return _clean(v).lower() in ("3", "3.0")


def _is_mono_spp(v: str) -> bool:
    return _clean(v).lower() in ("1", "1.0")


def _to_abs(rel: str, image_root: Path, strip_prefix: str) -> Path:
    if rel.startswith(strip_prefix):
        return image_root / rel[len(strip_prefix):]
    return image_root / rel


def _channel_deltas_rgb(im: Image.Image) -> tuple[float, float, float]:
    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    r = arr[..., 0].astype(np.float32)
    g = arr[..., 1].astype(np.float32)
    b = arr[..., 2].astype(np.float32)
    return (
        float(np.mean(np.abs(r - g))),
        float(np.mean(np.abs(g - b))),
        float(np.mean(np.abs(r - b))),
    )


def _classify_pixel(packed: tuple[str, str, str, float]) -> dict:
    rel, root_s, strip, threshold = packed
    abs_p = _to_abs(rel, Path(root_s), strip)
    if not abs_p.is_file():
        return {"status": "missing_file", "image_path": rel}
    try:
        with Image.open(abs_p) as im:
            dg, db, drb = _channel_deltas_rgb(im)
    except Exception:
        return {"status": "read_error", "image_path": rel}
    dmax = max(dg, db, drb)
    return {
        "status": "ok",
        "image_path": rel,
        "delta_max": dmax,
        "keep": dmax >= threshold,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--all-path", type=Path, default=DEFAULT_ALL_CSV)
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMG_ROOT,
                   help="Dataset root. Only used for the pixel-heuristic branch.")
    p.add_argument("--strip-prefix", default=DEFAULT_STRIP,
                   help='Strip this prefix from image_path before joining --image-root.')
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--pixel-threshold", type=float, default=DEFAULT_PIXEL_THRESHOLD,
                   help="Pixel-heuristic cutoff: keep as color when delta_max >= this.")
    p.add_argument("--no-pixel-heuristic", action="store_true",
                   help="Skip step 3; rows with both DICOM fields empty are recorded "
                        "with is_color=False and color_source='unknown'.")
    p.add_argument("--workers", type=int, default=0,
                   help="Process workers for pixel branch (0 = auto).")
    p.add_argument("--max-rows", type=int, default=None,
                   help="Cap input rows (useful for smoke tests).")
    p.add_argument("--report-every", type=int, default=DEFAULT_REPORT_EVERY)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_csv = args.all_path.resolve()
    image_root = args.image_root.resolve()
    out_csv = args.output.resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.is_file():
        raise FileNotFoundError(input_csv)
    if not args.no_pixel_heuristic and not image_root.is_dir():
        raise FileNotFoundError(image_root)

    workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 4) - 1)

    print(f"[label-color] input  : {input_csv}")
    print(f"[label-color] output : {out_csv}")
    print(f"[label-color] rules  : 1) {COLOR_SPECS_COL} == COLOR  "
          f"2) {SPP_COL} in {{3,3.0}}  "
          f"3) pixel delta_max >= {args.pixel_threshold}"
          + (" (DISABLED)" if args.no_pixel_heuristic else ""))

    stats = {
        "total": 0,
        "kept_specs": 0,
        "dropped_specs_noncolor": 0,
        "kept_spp": 0,
        "dropped_spp_mono": 0,
        "needs_pixel": 0,
        "pixel_kept": 0,
        "pixel_dropped_gray": 0,
        "pixel_missing_file": 0,
        "pixel_read_error": 0,
        "empty_image_path": 0,
    }

    # One entry per input row: (image_path, is_color, color_source, delta_max_or_None).
    # Pixel rows are filled in after the CSV pass; we keep their index so we can
    # replace the placeholder in-order.
    rows_buffer: list[tuple[str, bool, str, float | None]] = []
    pixel_queue: list[tuple[int, str]] = []  # (rows_buffer index, image_path)

    with input_csv.open(encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        if COLOR_SPECS_COL not in (reader.fieldnames or []):
            raise SystemExit(f"Column '{COLOR_SPECS_COL}' not in {input_csv}")
        if SPP_COL not in (reader.fieldnames or []):
            raise SystemExit(f"Column '{SPP_COL}' not in {input_csv}")
        if KEY_COL not in (reader.fieldnames or []):
            raise SystemExit(f"Column '{KEY_COL}' not in {input_csv}")
        for row_index, row in enumerate(reader):
            if args.max_rows is not None and row_index >= args.max_rows:
                break
            stats["total"] += 1
            ipp = _clean(row.get(KEY_COL, ""))
            if not ipp:
                stats["empty_image_path"] += 1
                continue
            specs = row.get(COLOR_SPECS_COL, "")
            spp = row.get(SPP_COL, "")

            if not _is_missing(specs):
                if _is_color_specs(specs):
                    stats["kept_specs"] += 1
                    rows_buffer.append((ipp, True, "specs", None))
                else:
                    stats["dropped_specs_noncolor"] += 1
                    rows_buffer.append((ipp, False, "specs", None))
                continue

            if not _is_missing(spp):
                if _is_color_spp(spp):
                    stats["kept_spp"] += 1
                    rows_buffer.append((ipp, True, "spp", None))
                elif _is_mono_spp(spp):
                    stats["dropped_spp_mono"] += 1
                    rows_buffer.append((ipp, False, "spp", None))
                else:
                    rows_buffer.append((ipp, False, "spp", None))
                continue

            stats["needs_pixel"] += 1
            if args.no_pixel_heuristic:
                rows_buffer.append((ipp, False, "unknown", None))
            else:
                rows_buffer.append((ipp, False, "pixel", None))  # placeholder; filled below
                pixel_queue.append((len(rows_buffer) - 1, ipp))

            if args.report_every and stats["total"] % args.report_every == 0:
                print(
                    f"[label-color] csv-pass read={stats['total']:,} "
                    f"kept_specs={stats['kept_specs']:,} kept_spp={stats['kept_spp']:,} "
                    f"needs_pixel={stats['needs_pixel']:,}"
                )

    print(
        f"[label-color] csv-pass done: read={stats['total']:,} "
        f"kept_specs={stats['kept_specs']:,} kept_spp={stats['kept_spp']:,} "
        f"needs_pixel={stats['needs_pixel']:,}"
    )

    if pixel_queue:
        print(f"[label-color] pixel-branch: scanning {len(pixel_queue):,} images on {workers} workers...")
        packed = (
            (rel, str(image_root), args.strip_prefix, args.pixel_threshold)
            for _idx, rel in pixel_queue
        )
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for (idx, rel), r in zip(
                pixel_queue,
                ex.map(_classify_pixel, packed, chunksize=16),
                strict=True,
            ):
                done += 1
                st = r.get("status", "")
                if st == "missing_file":
                    stats["pixel_missing_file"] += 1
                    rows_buffer[idx] = (rel, False, "pixel_missing_file", None)
                elif st == "read_error":
                    stats["pixel_read_error"] += 1
                    rows_buffer[idx] = (rel, False, "pixel_read_error", None)
                elif st == "ok":
                    dmax = float(r["delta_max"])
                    if r["keep"]:
                        stats["pixel_kept"] += 1
                        rows_buffer[idx] = (rel, True, "pixel", dmax)
                    else:
                        stats["pixel_dropped_gray"] += 1
                        rows_buffer[idx] = (rel, False, "pixel", dmax)
                if args.report_every and done % args.report_every == 0:
                    print(
                        f"[label-color] pixel-pass {done:,}/{len(pixel_queue):,} "
                        f"kept={stats['pixel_kept']:,} dropped_gray={stats['pixel_dropped_gray']:,}"
                    )

    with out_csv.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["image_path", "is_color", "color_source", "color_delta_max"])
        for ipp, is_color, source, dmax in rows_buffer:
            writer.writerow([
                ipp,
                "true" if is_color else "false",
                source,
                "" if dmax is None else f"{dmax:.4f}",
            ])

    total_color = stats["kept_specs"] + stats["kept_spp"] + stats["pixel_kept"]
    total_bw = (
        stats["dropped_specs_noncolor"]
        + stats["dropped_spp_mono"]
        + stats["pixel_dropped_gray"]
        + stats["pixel_missing_file"]
        + stats["pixel_read_error"]
    )
    print(
        "\n[label-color] summary"
        f"\n  total rows read              : {stats['total']:,}"
        f"\n  empty image_path             : {stats['empty_image_path']:,}"
        f"\n  kept via specs==COLOR        : {stats['kept_specs']:,}"
        f"\n  dropped specs!=COLOR         : {stats['dropped_specs_noncolor']:,}"
        f"\n  kept via spp in {{3,3.0}}      : {stats['kept_spp']:,}"
        f"\n  dropped spp in {{1,1.0}}       : {stats['dropped_spp_mono']:,}"
        f"\n  needed pixel branch          : {stats['needs_pixel']:,}"
        f"\n  pixel kept (>= {args.pixel_threshold})         : {stats['pixel_kept']:,}"
        f"\n  pixel dropped gray           : {stats['pixel_dropped_gray']:,}"
        f"\n  pixel missing file           : {stats['pixel_missing_file']:,}"
        f"\n  pixel read error             : {stats['pixel_read_error']:,}"
        f"\n  TOTAL is_color=True          : {total_color:,}"
        f"\n  TOTAL is_color=False         : {total_bw:,}"
    )


if __name__ == "__main__":
    main()
