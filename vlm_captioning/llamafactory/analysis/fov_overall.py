#!/usr/bin/env python3
"""Overall LLM-graded precision/recall/F1 by field-of-view class, and share of test exams with each fundus
field documented. Patient-level bootstrap (seed 42). Aggregates only.
    python fov_overall.py --out <data disk>/paper/fov_overall.json"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import paper_stats as ps
from periph_by_fov import fov_class, FOV
from llm_prompting_notes import documented_region_note_fields
MODELS = ["MedGemma 4B", "Gemma 3 4B", "Qwen3-VL 4B"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
verd = {m: {ps._stem(r["id"]): r for r in map(json.loads, ps.RUNS[m][1].open())} for m in MODELS}
want = set().union(*map(set, verd.values())); fov, flds = {}, {}
csv.field_size_limit(10**9)
with ps.ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k = ps._stem(row.get("image_name", ""))
        if k in want and k not in fov:
            fov[k] = fov_class(row); flds[k] = {kl for _p, kl, _v in documented_region_note_fields(row)}
ids = sorted(k for k in fov if fov[k] in FOV)
labels = sorted(set().union(*flds.values()))
out = {"n": len(ids), "field_documented": {c: {"n": sum(fov[k] == c for k in ids), **{l: round(float(np.mean([l in flds[k] for k in ids if fov[k] == c])), 4) for l in labels},
       "all_fields": round(float(np.mean([len(flds[k]) == len(labels) for k in ids if fov[k] == c])), 4)} for c in FOV}, "models": {}}
out["field_documented"]["All"] = {l: round(float(np.mean([l in flds[k] for k in ids])), 4) for l in labels}
patients = sorted({i.split("_")[0] for i in ids}); pidx = {p: n for n, p in enumerate(patients)}
rng = np.random.default_rng(42)
W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients)) for _ in range(args.n_boot)]).astype(np.float64)
ci = lambda pt, b: [round(float(pt), 4), round(float(np.nanpercentile(b, 2.5)), 4), round(float(np.nanpercentile(b, 97.5)), 4)]  # noqa: E731
def met(S):
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = S[..., 2] / S[..., 3], S[..., 0] / S[..., 1]
        return {"precision": p, "recall": r, "f1": ps.f1v(np.nan_to_num(p), np.nan_to_num(r))}
for m in MODELS:
    M = np.zeros((len(FOV), len(patients), 4))
    for i in ids:
        v = verd[m].get(i)
        if not v or v.get("parse_error"): continue
        c = ps.counts(v); M[list(FOV).index(fov[i]), pidx[i.split("_")[0]]] += [c["covered"], c["note_findings"], c["supported"], c["report_findings"]]
    pts = [met(M[g].sum(0)) for g in range(len(FOV))]; bts = [met(W @ M[g]) for g in range(len(FOV))]
    res = {c: {k: ci(pts[g][k], bts[g][k]) for k in pts[g]} for g, c in enumerate(FOV)}
    res["UWF - Conventional"] = {k: ci(pts[0][k] - pts[-1][k], bts[0][k] - bts[-1][k]) for k in pts[0]}
    out["models"][m] = res
args.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out))
