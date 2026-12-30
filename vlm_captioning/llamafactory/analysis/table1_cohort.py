#!/usr/bin/env python3
"""Table 1 cohort characteristics for the training set, validation monitoring subset and test evaluation subset.
Aggregates only.   python table1_cohort.py <out.json>"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_stats as ps  # noqa: E402
from f1_by_demographics import age_band  # noqa: E402
from periph_by_fov import fov_class  # noqa: E402

D = Path("/path/to/fundus_vlm/data/lf_70_15_15")
sets = {"train": [json.loads(l)["images"][0] for l in (D / "no_metadata_colour/train.jsonl").open()],
        "val": [json.loads(l)["images"][0] for l in (D / "no_metadata_colour/val_5k.jsonl").open()]}
test_ids = {l.split("\t")[0].strip() for l in (D.parent / "eval_subsets/test_exam5000.txt").open() if l.strip()}
sets["test"] = [json.loads(l)["images"][0] for l in (D / "no_metadata/test.jsonl").open() if json.loads(l)["id"] in test_ids]
key = {s: [ps._stem(p) for p in v] for s, v in sets.items()}
want = set().union(*map(set, key.values()))
eye = {}
for f in ("manifest_train.csv", "manifest_val.csv", "manifest_test.csv"):
    with (D / f).open() as fh:
        for r in csv.DictReader(fh):
            eye[ps._stem(r["id"])] = (r["patient"], r["visit_date"], r["eye"])
info = {}
csv.field_size_limit(10**9)
with ps.ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k = ps._stem(row.get("image_name", ""))
        if k in want and k not in info:
            m = f"{row.get('DICOM_manufacturer', '')} {row.get('HRM_Manufacturer', '')}".lower()
            sex = {"1": "Male", "1.0": "Male", "True": "Male", "0": "Female", "0.0": "Female", "False": "Female"}.get(row.get("demo_male", ""), "Unknown")
            try:
                from datetime import date
                age = (date.fromisoformat(Path(row["image_name"]).name.split("_")[1]) - date.fromisoformat(row.get("demo_dob", "")[:10])).days / 365.25
            except Exception:
                age = None
            info[k] = {"sex": sex, "race": row.get("race", "") or "Unknown", "eth": {"1.0": "Hispanic", "1": "Hispanic", "0.0": "Not Hispanic", "0": "Not Hispanic"}.get(row.get("hispanic", ""), "Unknown"),
                       "age": age, "device": fov_class(row),
                       "abn": len(ps.source_entities_for_row(row)) > 0}
res = {}
for s, ks in key.items():
    ks = [k for k in ks if k in info]
    pat = {}
    for k in ks:
        pat.setdefault(k.split("_")[0], info[k])
    exams = {eye.get(k, (k.split("_")[0], k, "?")) for k in ks}
    ages = [info[k]["age"] for k in ks if info[k]["age"] is not None]
    unit = ks  # image level (test: one image per exam)
    pc = lambda field: dict(Counter(v[field] for v in pat.values()))  # noqa: E731
    res[s] = {"images": len(ks), "patients": len(pat), "exams": len(exams),
              "age_median": float(np.median(ages)), "age_q1": float(np.percentile(ages, 25)), "age_q3": float(np.percentile(ages, 75)),
              "sex": pc("sex"), "race": pc("race"), "ethnicity": pc("eth"),
              "device": dict(Counter(info[k]["device"] for k in unit)), "abnormal": sum(info[k]["abn"] for k in unit)}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
