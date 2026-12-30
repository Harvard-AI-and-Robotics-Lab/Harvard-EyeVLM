#!/usr/bin/env python3
"""Regional LLM-graded precision/recall/F1 of the fine-tuned models by imaging field of view (ultra-widefield
Optos, widefield CLARUS, conventional 20-50 degree cameras), with patient-level bootstrap CIs. Aggregates only.
    python periph_by_fov.py --out <data disk>/paper/fov_region_stats.json"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np


def fov_class(row):
    man = f"{row.get('DICOM_manufacturer', '')} {row.get('HRM_Manufacturer', '')}".lower()
    mod = f"{row.get('DICOM_model', '')} {row.get('HRM_ModelName', '')}".lower()
    if "optos" in man:
        return "Ultra-widefield"
    if "clarus" in mod:
        return "Widefield"
    return "Conventional" if man.strip() else "Unknown"


FOV = ["Ultra-widefield", "Widefield", "Conventional"]
MODELS = ["MedGemma 4B", "MedGemma 1.5 4B", "Gemma 3 4B", "Qwen3-VL 4B", "Qwen3-VL 8B", "MedMO 4B"]


def main():
    import paper_stats as ps
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    verd = {m: {ps._stem(r["id"]): r for r in map(json.loads, ps.RUNS[m][1].open())} for m in MODELS}
    want = set().union(*map(set, verd.values()))
    fov = {}
    csv.field_size_limit(10**9)
    with ps.ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = ps._stem(row.get("image_name", ""))
            if k in want and k not in fov:
                fov[k] = fov_class(row)
    patients = sorted({i.split("_")[0] for i in fov})
    pidx = {p: n for n, p in enumerate(patients)}
    rng = np.random.default_rng(42)
    W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
                  for _ in range(args.n_boot)]).astype(np.float64)
    keys = ["n", "periph_note_exam"] + [f"{r}|{k}" for r in ps.REGIONS for k in ("covered", "note", "supported", "report")]
    K = {k: i for i, k in enumerate(keys)}
    out = {"n_boot": args.n_boot, "exams": {}, "models": {}}
    for m in MODELS:
        M = {c: np.zeros((len(patients), len(keys))) for c in FOV}
        for i, v in verd[m].items():
            if v.get("parse_error") or fov.get(i) not in M:
                continue
            c = ps.counts(v)
            x = np.zeros(len(keys)); x[K["n"]] = 1
            for reg, rc in c["regions"].items():
                for k, kk in (("covered", "covered"), ("note", "note_findings"), ("supported", "supported"), ("report", "report_findings")):
                    x[K[f"{reg}|{k}"]] = rc[kk]
            x[K["periph_note_exam"]] = float(x[K["peripheral retina|note"]] > 0) if "peripheral retina|note" in K else np.nan
            M[fov[i]][pidx[i.split("_")[0]]] += x

        def met(S):
            with np.errstate(invalid="ignore", divide="ignore"):
                o = {"periph_note_rate": S[..., K["periph_note_exam"]] / S[..., K["n"]]}
                for r in ps.REGIONS:
                    p = S[..., K[f"{r}|supported"]] / S[..., K[f"{r}|report"]]
                    q = S[..., K[f"{r}|covered"]] / S[..., K[f"{r}|note"]]
                    o[f"{r}|precision"], o[f"{r}|recall"] = p, q
                    o[f"{r}|f1"] = ps.f1v(np.nan_to_num(p), np.nan_to_num(q))
            return o
        ci = lambda pt, b: [float(pt), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]  # noqa: E731
        res, boots, pts = {}, {}, {}
        for c in FOV:
            pts[c], boots[c] = met(M[c].sum(0)), met(W @ M[c])
            res[c] = {"n_exams": int(M[c][:, K["n"]].sum()), **{k: ci(pts[c][k], boots[c][k]) for k in pts[c]}}
            out["exams"][c] = res[c]["n_exams"]
        for c in ("Ultra-widefield", "Widefield"):
            res[f"{c} − Conventional"] = {k: ci(pts[c][k] - pts["Conventional"][k], boots[c][k] - boots["Conventional"][k])
                                          for k in pts[c]}
        out["models"][m] = res
        pr = lambda c: res[c]["peripheral retina|f1"] if "peripheral retina|f1" in res[c] else None  # noqa: E731
        print(m, {c: [round(x, 3) for x in pr(c)] for c in FOV}, flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
