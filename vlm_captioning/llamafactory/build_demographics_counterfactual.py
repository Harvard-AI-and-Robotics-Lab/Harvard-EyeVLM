#!/usr/bin/env python3
"""Counterfactual demographics test cell: each test prompt keeps its own image and wording, but its
demographic phrase is replaced by the phrase of another patient (different patient, different phrase).

The demographic phrase of a record is the text that the demographics prompt inserts into the record's own
no_metadata prompt (longest common prefix / suffix). Running a demographics-trained model on this cell and
comparing with the factual demographics cell measures how much the stated demographics change the report.

    python vlm_captioning/llamafactory/build_demographics_counterfactual.py --ids <test_exam5000.txt>

Writes <data-dir>/demographics_cf/test.jsonl (patient data: keep it on the data disk). Prints counts only.
"""

import argparse
import json
import random
from pathlib import Path

DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")


def user_text(r: dict) -> str:
    return next(m["content"] for m in r["messages"] if m["role"] == "user")


def split_phrase(base: str, demo: str) -> tuple[str, str, str]:
    """demo == prefix + phrase + suffix, with base == prefix + suffix."""
    p = 0
    while p < min(len(base), len(demo)) and base[p] == demo[p]:
        p += 1
    s = 0
    while s < min(len(base), len(demo)) - p and base[-1 - s] == demo[-1 - s]:
        s += 1
    return demo[:p], demo[p:len(demo) - s], demo[len(demo) - s:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ids = {line.split("\t")[0].strip() for line in args.ids.open() if line.strip()}
    load = lambda c: {r["id"]: r for r in map(json.loads, (args.data_dir / c / "test.jsonl").open()) if r["id"] in ids}  # noqa: E731
    base, demo = load("no_metadata"), load("demographics")
    keys = sorted(set(base) & set(demo))
    parts = {k: split_phrase(user_text(base[k]), user_text(demo[k])) for k in keys}
    assert all(user_text(base[k]) == parts[k][0] + parts[k][2] for k in keys), "demographics prompt is not base + phrase"
    patient = lambda k: demo[k]["images"][0].split("/")[0]  # noqa: E731

    order = keys[:]
    random.Random(args.seed).shuffle(order)
    out_dir = args.data_dir / "demographics_cf"
    out_dir.mkdir(exist_ok=True)
    n_same = 0
    with (out_dir / "test.jsonl").open("w") as f:
        for n, k in enumerate(order):
            donor = None
            for step in range(1, len(order)):
                j = order[(n + step) % len(order)]
                if patient(j) != patient(k) and parts[j][1] != parts[k][1]:
                    donor = j
                    break
            if donor is None:
                donor, n_same = k, n_same + 1
            r = json.loads(json.dumps(demo[k]))
            for m in r["messages"]:
                if m["role"] == "user":
                    m["content"] = parts[k][0] + parts[donor][1] + parts[k][2]
            r["cf_donor"] = donor
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(keys)} records; demographic phrase swapped in {len(keys) - n_same}, unchanged in {n_same}")


if __name__ == "__main__":
    main()
