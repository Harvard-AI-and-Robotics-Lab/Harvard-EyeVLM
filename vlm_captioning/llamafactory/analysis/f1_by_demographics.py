#!/usr/bin/env python3
"""Clinical F1 by demographic subgroup (sex, age band, race, ethnicity) for prediction files on the same
test exams, plus a paired bootstrap of overall F1 against a baseline. Prints aggregate counts only and
hides subgroups with fewer than --min-n exams.

    python f1_by_demographics.py --baseline LABEL label=preds.jsonl [label=preds.jsonl ...]
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]  # repository root
ALL_CSV = Path("/path/to/Clip_Fundus_224_Final/annotations/all.csv")
sys.path.insert(0, str(REPO / "vlm_captioning" / "src"))
sys.path.insert(0, str(REPO / "vlm_captioning" / "training" / "scripts"))
from evaluate_captioning_metrics import _stem  # noqa: E402
from llm_prompting_notes import extract_caption_entities, source_entities_for_row  # noqa: E402


def f1(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def age_band(dob: str, image: str) -> str:
    try:
        born = date.fromisoformat(dob[:10])
        seen = date.fromisoformat(Path(image).name.split("_")[1])
    except (ValueError, IndexError):
        return "unknown"
    age = (seen - born).days / 365.25
    return "<40" if age < 40 else "40-59" if age < 60 else "60-74" if age < 75 else "75+"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-n", type=int, default=50)
    args = ap.parse_args()

    runs = {}
    for spec in args.runs:
        label, path = spec.split("=", 1)
        runs[label] = {_stem(r["id"]): r["prediction"] for r in map(json.loads, Path(path).open())}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    wanted, src, groups = set(ids), {}, {}
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = _stem(row.get("image_name", ""))
            if k in wanted and k not in src:
                src[k] = source_entities_for_row(row)
                sex = {"1": "male", "1.0": "male", "True": "male", "0": "female", "0.0": "female", "False": "female"}.get(row.get("demo_male", ""), "unknown")
                groups[k] = {"sex": sex, "age": age_band(row.get("demo_dob", ""), row.get("image_name", "")),
                             "race": row.get("race", "") or "unknown", "hispanic": row.get("hispanic", "") or "unknown"}
    ids = [i for i in ids if i in src]
    per = {lab: [(len(p & src[i]), len(p - src[i]), len(src[i] - p))
                 for i, p in ((i, extract_caption_entities(preds[i])) for i in ids)] for lab, preds in runs.items()}

    labels = list(runs)
    print(f"{len(ids)} exams\n" + "subgroup".ljust(36) + "n".rjust(6) + "".join(f"{lab[:18]:>20}" for lab in labels))
    for field in ("sex", "age", "race", "hispanic"):
        by = defaultdict(list)
        for k, i in enumerate(ids):
            by[groups[i][field]].append(k)
        for value, idx in sorted(by.items(), key=lambda kv: -len(kv[1])):
            if len(idx) < args.min_n:
                continue
            cells = [f1(*(sum(per[lab][k][j] for k in idx) for j in range(3))) for lab in labels]
            print(f"{field + ': ' + value[:28]:36}{len(idx):6}" + "".join(f"{c:20.3f}" for c in cells))
    cells = [f1(*map(sum, zip(*per[lab]))) for lab in labels]
    print(f"{'all':36}{len(ids):6}" + "".join(f"{c:20.3f}" for c in cells))

    rng, n = random.Random(0), len(ids)
    deltas = {lab: [] for lab in labels if lab != args.baseline}
    for _ in range(args.n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        base = f1(*(sum(per[args.baseline][k][j] for k in idx) for j in range(3)))
        for lab in deltas:
            deltas[lab].append(f1(*(sum(per[lab][k][j] for k in idx) for j in range(3))) - base)
    print(f"\nPaired bootstrap ({args.n_boot}x) of clinical F1 minus {args.baseline}:")
    for lab, d in deltas.items():
        d.sort()
        point = f1(*map(sum, zip(*per[lab]))) - f1(*map(sum, zip(*per[args.baseline])))
        print(f"  {lab:28} delta {point:+.4f}  95% CI [{d[int(.025 * len(d))]:+.4f}, {d[int(.975 * len(d))]:+.4f}]")


if __name__ == "__main__":
    main()
