#!/usr/bin/env python3
"""Supplementary table: imaging devices (manufacturer, model, field-of-view class) by partition. Aggregates only.
    python device_table.py <out.json>"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_stats as ps  # noqa: E402
from periph_by_fov import fov_class  # noqa: E402

D = Path("/path/to/fundus_vlm/data/lf_70_15_15")
sets = {"train": [json.loads(l)["images"][0] for l in (D / "no_metadata_colour/train.jsonl").open()],
        "val": [json.loads(l)["images"][0] for l in (D / "no_metadata_colour/val_5k.jsonl").open()]}
test_ids = {l.split("\t")[0].strip() for l in (D.parent / "eval_subsets/test_exam5000.txt").open() if l.strip()}
sets["test"] = [json.loads(l)["images"][0] for l in (D / "no_metadata/test.jsonl").open() if json.loads(l)["id"] in test_ids]
key = {s: Counter(ps._stem(p) for p in v) for s, v in sets.items()}
want = set().union(*key.values())

def norm(row):
    man = (row.get("DICOM_manufacturer") or row.get("HRM_Manufacturer") or "").strip()
    mod = (row.get("DICOM_model") or row.get("HRM_ModelName") or "").strip()
    m = man.lower()
    if "optos" in m: man = "Optos"
    elif "zeiss" in m: man = "Carl Zeiss Meditec"
    elif "topcon" in m: man = "Topcon"
    elif "canon" in m: man = "Canon"
    mm = mod.lower().replace(" ", "")
    if man == "Topcon" and (mm.startswith("imagenet") or mm == "topcon"):
        mod = "IMAGEnet R4" if "r4" in mm else ("IMAGEnet (model not recorded)" if mm == "topcon" else "IMAGEnet")
    return man or "Not recorded", mod or "Not recorded"

info = {}
csv.field_size_limit(10**9)
with ps.ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k = ps._stem(row.get("image_name", ""))
        if k in want and k not in info:
            info[k] = (*norm(row), fov_class(row))
out = defaultdict(lambda: {"fov": "", "train": 0, "val": 0, "test": 0})
for s, c in key.items():
    for k, n in c.items():
        man, mod, fov = info.get(k, ("Not recorded", "Not recorded", "Unknown"))
        r = out[f"{man}|{mod}"]; r["fov"] = fov; r[s] += n
res = {"totals": {s: sum(c.values()) for s, c in key.items()},
       "devices": dict(sorted(out.items(), key=lambda kv: -(kv[1]["train"] + kv[1]["test"])))}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
for k, v in res["devices"].items():
    print(f"{k:55s} {v['fov']:16s} {v['train']:7d} {v['val']:5d} {v['test']:5d}")
print(res["totals"])
