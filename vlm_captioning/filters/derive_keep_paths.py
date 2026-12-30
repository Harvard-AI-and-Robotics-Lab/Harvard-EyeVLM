#!/usr/bin/env python3
"""Filter image_labels.csv into a keep-paths CSV for build_captioning_dataset.

The output is a single-column CSV with header 'image_path' — exactly the
format accepted by build_captioning_dataset.py's --keep-paths argument
(see caption_utils.load_keep_paths).

Default filter keeps only fundus images (is_fundus == True). Override via
--filter with a Python boolean expression over the columns is_color,
is_fundus (booleans), and color_source / color_delta_max / p_fundus /
p_external (strings; cast yourself if needed). For example:

  --filter "is_fundus"                       # default
  --filter "is_fundus and is_color"          # color fundus only
  --filter "is_fundus and not is_color"      # B&W fundus only

The expression is eval'd with __builtins__ disabled, so only the column
names are reachable.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LABELS = SCRIPT_DIR / "cache" / "image_labels.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "cache" / "keep_fundus.csv"
DEFAULT_FILTER = "is_fundus"


def _coerce_bool(v: str) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes", "y")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, default=DEFAULT_LABELS,
                   help="image_labels.csv from build_image_labels.py")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Destination CSV with a single 'image_path' column.")
    p.add_argument("--filter", default=DEFAULT_FILTER,
                   help='Boolean expression. Defaults to "is_fundus". '
                        'Variables: is_color, is_fundus (bool); '
                        'color_source, color_delta_max, p_fundus, p_external (str).')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    labels = args.labels.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if not labels.is_file():
        raise SystemExit(f"labels CSV not found: {labels}")

    try:
        compiled = compile(args.filter, "<filter>", "eval")
    except SyntaxError as exc:
        raise SystemExit(f"--filter is not a valid Python expression: {exc}")

    n_in = 0
    n_kept = 0
    n_eval_errors = 0
    with labels.open(encoding="utf-8", newline="") as fin, \
         output.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        if "image_path" not in (reader.fieldnames or []):
            raise SystemExit(f"'image_path' column missing in {labels}")
        writer = csv.writer(fout)
        writer.writerow(["image_path"])
        for row in reader:
            n_in += 1
            ctx = {
                "image_path": row.get("image_path", ""),
                "is_color": _coerce_bool(row.get("is_color", "")),
                "is_fundus": _coerce_bool(row.get("is_fundus", "")),
                "color_source": row.get("color_source", ""),
                "color_delta_max": row.get("color_delta_max", ""),
                "p_fundus": row.get("p_fundus", ""),
                "p_external": row.get("p_external", ""),
            }
            try:
                keep = bool(eval(compiled, {"__builtins__": {}}, ctx))
            except Exception as exc:
                if n_eval_errors == 0:
                    print(f"[derive] WARNING: filter eval error on row {n_in}: {exc}", file=sys.stderr)
                n_eval_errors += 1
                continue
            if keep:
                writer.writerow([ctx["image_path"]])
                n_kept += 1

    print(
        f"[derive] input rows : {n_in:,}\n"
        f"[derive] kept rows  : {n_kept:,} ({100*n_kept/n_in:.2f}% of input)\n"
        f"[derive] eval errors: {n_eval_errors:,}\n"
        f"[derive] output     : {output}"
    )


if __name__ == "__main__":
    main()
