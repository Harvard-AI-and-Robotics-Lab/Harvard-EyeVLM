#!/usr/bin/env python3
"""Pick one test image per exam (patient, date, eye) for single-image evaluation.

Scoring every image would weight an exam by its image count, and a long angiography series is one
exam with dozens of frames. So each exam contributes one image: a colour photograph when the exam has
one (colour classifier p >= 0.90), else a grayscale one, chosen with a seeded draw. --n-exams then takes
whole patients from a seeded shuffle, so every model is scored on the same exams.

    python vlm_captioning/llamafactory/make_exam_subset.py --n-exams 5000 \
        --output <data disk>/data/eval_subsets/test_exam5000.txt
"""

import argparse
import json
import random
import re
from pathlib import Path

DATA = Path("/path/to/fundus_vlm/data/lf_70_15_15/no_metadata/test.jsonl")
COLOUR = Path("/path/to/fundus_vlm/data/gen_filters/colour_p090_ids.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--colour", type=Path, default=COLOUR)
    ap.add_argument("--n-exams", type=int, default=None, help="omit to keep every exam")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    colour = {line.strip().split("/images/", 1)[-1] for line in args.colour.open()}
    exams: dict[tuple, list[tuple[bool, str]]] = {}
    for line in args.data.open():
        r = json.loads(line)
        image = r["images"][0]
        patient, date = Path(image).name.split("_")[:2]
        eye = re.search(r"\b(left|right) eye\b", r["messages"][0]["content"])
        eye = eye.group(1) if eye else "unknown"  # ~0.5% of prompts say only "the eye"
        exams.setdefault((patient, date, eye), []).append((image in colour, r["id"]))

    rng = random.Random(args.seed)
    by_patient: dict[str, list[tuple[str, bool]]] = {}
    for key in sorted(exams):
        images = sorted(exams[key], key=lambda x: x[1])
        pool = [i for i in images if i[0]] or images
        is_colour, rid = rng.choice(pool)
        by_patient.setdefault(key[0], []).append((rid, is_colour))

    patients = sorted(by_patient)
    rng.shuffle(patients)
    chosen: list[tuple[str, bool]] = []
    for p in patients:
        if args.n_exams is not None and len(chosen) >= args.n_exams:
            break
        chosen.extend(by_patient[p])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{rid}\t{'colour' if c else 'grayscale'}\n" for rid, c in chosen))
    n_colour = sum(c for _, c in chosen)
    print(f"{len(exams)} exams in test; wrote {len(chosen)} ({n_colour} colour, {len(chosen) - n_colour} grayscale) "
          f"from {len(set(Path(r).name.split('_')[0] for r, _ in chosen))} patients to {args.output}")


if __name__ == "__main__":
    main()
