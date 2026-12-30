#!/usr/bin/env python3
"""Restrict a training cell (default no_metadata) to a subset of images (colour photographs, one device family).

    python vlm_captioning/llamafactory/build_subset.py --colour --device optos --name no_metadata_optos_colour
    python vlm_captioning/llamafactory/build_subset.py --colour --source demographics_device --name demographics_device_colour

Colour = generation-line colour classifier p >= 0.90 (gen_filters/colour_p090_ids.csv), the same list as the
no_metadata_colour cell. Device = DICOM_manufacturer / HRM_Manufacturer in all.csv ("optos" matches Optos and
its Silverstone / California models). val_5k is copied unfiltered so eval loss stays comparable across cells;
test is not touched (score on test_exam5000 and split by device afterwards).
Writes <data-dir>/<name>/{train,val_5k}.jsonl + README.txt and registers fundus_<name>_{train,val_5k}.
The output holds patient identifiers: keep it on the data disk.
"""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")
COLOUR = Path("/path/to/fundus_vlm/data/gen_filters/colour_p090_ids.csv")
ALL_CSV = Path("/path/to/Clip_Fundus_224_Final/annotations/all.csv")


def device_images(device: str) -> set[str]:
    """Image paths (relative to the image root) whose manufacturer contains `device`."""
    keep = set()
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            maker = f"{row.get('DICOM_manufacturer', '')} {row.get('HRM_Manufacturer', '')}".lower()
            if device in maker and "/images/" in row.get("image_path", ""):
                keep.add(row["image_path"].split("/images/", 1)[1])
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output cell name, e.g. no_metadata_optos_colour")
    ap.add_argument("--colour", action="store_true", help="keep colour photographs only")
    ap.add_argument("--device", default=None, help="manufacturer substring, e.g. optos")
    ap.add_argument("--exclude-device", default=None, help="drop images whose manufacturer contains this substring")
    ap.add_argument("--sample", type=int, default=None, help="then keep a seeded random sample of this many rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source", default="no_metadata", help="cell to filter (its prompts are kept)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    filters, rules = [], []
    if args.colour:
        colour = {line.strip().split("/images/", 1)[-1] for line in COLOUR.open()}
        filters.append(lambda img: img in colour)
        rules.append("colour (gen_filters/colour_p090_ids.csv, p>=0.90)")
    if args.device:
        dev = device_images(args.device.lower())
        filters.append(lambda img: img in dev)
        rules.append(f"manufacturer contains '{args.device}' (all.csv DICOM_manufacturer / HRM_Manufacturer)")
    if args.exclude_device:
        excl = device_images(args.exclude_device.lower())
        filters.append(lambda img: img not in excl)
        rules.append(f"manufacturer does not contain '{args.exclude_device}' (all.csv DICOM_manufacturer / HRM_Manufacturer)")

    src, out = args.data_dir / args.source, args.data_dir / args.name
    out.mkdir(exist_ok=True)
    n_in, kept = 0, []
    with (src / "train.jsonl").open() as fi:
        for line in fi:
            n_in += 1
            if all(f(json.loads(line)["images"][0]) for f in filters):
                kept.append(line)
    if args.sample is not None and args.sample < len(kept):
        idx = sorted(random.Random(args.seed).sample(range(len(kept)), args.sample))  # keep the source order
        kept = [kept[i] for i in idx]
        rules.append(f"a random sample of {args.sample} rows (seed {args.seed})")
    with (out / "train.jsonl").open("w") as fo:
        fo.writelines(kept)
    n_out = len(kept)
    shutil.copyfile(src / "val_5k.jsonl", out / "val_5k.jsonl")
    note = (f"{args.source} train restricted to {' and '.join(rules)}: {n_out} of {n_in} rows. "
            f"val_5k is the unfiltered {args.source} val_5k so eval loss stays comparable.\n")
    (out / "README.txt").write_text(note)

    info_path = args.data_dir / "dataset_info.json"
    info = json.loads(info_path.read_text())
    for split in ("train", "val_5k"):
        info[f"fundus_{args.name}_{split}"] = {
            "file_name": str(out / f"{split}.jsonl"),
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(note.strip())


if __name__ == "__main__":
    main()
