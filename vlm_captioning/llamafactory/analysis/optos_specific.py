#!/usr/bin/env python3
"""Device-specific training check: MedGemma 4B fine-tuned on all devices vs on Optos only, LLM-graded
precision/recall/F1 on the Optos ultra-widefield test exams (paired patient-level bootstrap, seed 42). Aggregates only.
    python optos_specific.py --out <data disk>/paper/optos_specific.json"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import paper_stats as ps
from periph_by_fov import fov_class, FOV
A, B = "MedGemma 4B", "MedGemma 4B Optos-only"
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
verd = {m: {ps._stem(r["id"]): r for r in map(json.loads, ps.RUNS[m][1].open())} for m in (A, B)}
print({m: len(v) for m, v in verd.items()}, flush=True)
want = set(verd[A]) | set(verd[B]); fov = {}
csv.field_size_limit(10**9)
with ps.ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k = ps._stem(row.get("image_name", ""))
        if k in want and k not in fov: fov[k] = fov_class(row)
out = {"n_verdicts": {m: len(v) for m, v in verd.items()}, "by_fov": {}}
rng = np.random.default_rng(42)
for c in FOV:
    ids = sorted(k for k in set(verd[A]) & set(verd[B]) if fov.get(k) == c and not verd[A][k].get("parse_error") and not verd[B][k].get("parse_error"))
    if not ids: out["by_fov"][c] = {"n": 0}; continue
    patients = sorted({i.split("_")[0] for i in ids}); pidx = {p: n for n, p in enumerate(patients)}
    W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients)) for _ in range(args.n_boot)]).astype(np.float64)
    def met(S):
        with np.errstate(invalid="ignore", divide="ignore"):
            p, r = S[..., 2] / S[..., 3], S[..., 0] / S[..., 1]
            return {"precision": p, "recall": r, "f1": ps.f1v(np.nan_to_num(p), np.nan_to_num(r))}
    ci = lambda pt, b: [round(float(pt), 4), round(float(np.nanpercentile(b, 2.5)), 4), round(float(np.nanpercentile(b, 97.5)), 4)]  # noqa: E731
    res = {"n": len(ids)}; pts, bts = {}, {}
    for m in (A, B):
        M = np.zeros((len(patients), 4))
        for i in ids:
            cc = ps.counts(verd[m][i]); M[pidx[i.split("_")[0]]] += [cc["covered"], cc["note_findings"], cc["supported"], cc["report_findings"]]
        pts[m], bts[m] = met(M.sum(0)), met(W @ M); res[m] = {k: ci(pts[m][k], bts[m][k]) for k in pts[m]}
    res["Optos-only - all devices"] = {k: ci(pts[B][k] - pts[A][k], bts[B][k] - bts[A][k]) for k in pts[A]}
    out["by_fov"][c] = res
args.out.write_text(json.dumps(out, indent=1)); print(json.dumps(out))
