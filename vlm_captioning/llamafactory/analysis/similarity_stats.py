#!/usr/bin/env python3
"""LLM-graded similarity (0-100, judge_similarity.py) with patient-level bootstrap CIs (aggregates only).

Mean similarity per run over all exams, over exams whose note documents an abnormal concept, over exams
whose note does not, and by test device; paired differences for the comparisons of paper_stats.py.
Same patient draws (seed 42) as paper_stats.py.

    python similarity_stats.py --sim <dir of name.jsonl> --out <data disk>/paper/similarity_stats.json
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_stats import ALL_CSV, PAIRS, RUNS, _stem, source_entities_for_row  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--judge-abnormal", action="store_true",
                    help="define abnormal-note exams by the judge's note_abnormal (majority over runs) instead of the rule-based concepts")
    args = ap.parse_args()

    sim, err, votes = {}, {}, {}
    for lab, (_, jf) in RUNS.items():
        recs = [json.loads(l) for l in (args.sim / jf.name).open()]
        sim[lab] = {_stem(r["id"]): r["similarity"] for r in recs if "similarity" in r}
        err[lab] = len(recs) - len(sim[lab])
        for r in recs:
            if r.get("note_abnormal") is not None:
                v = votes.setdefault(_stem(r["id"]), [0, 0])
                v[0] += bool(r["note_abnormal"]); v[1] += 1
    want = set().union(*map(set, sim.values()))
    grp = {}
    csv.field_size_limit(10**9)
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = _stem(row.get("image_name", ""))
            if k in want and k not in grp:
                m = f"{row.get('DICOM_manufacturer', '')} {row.get('HRM_Manufacturer', '')}".lower()
                grp[k] = {"abnormal": bool(source_entities_for_row(row)),
                          "device": "Optos" if "optos" in m else ("unknown" if not m.strip() else "other")}
    if args.judge_abnormal:
        for k, g in grp.items():
            if k in votes:
                g["abnormal"] = votes[k][0] * 2 > votes[k][1]
        print("judge note_abnormal: unanimous over runs in %.1f%% of exams; abnormal %.1f%%" % (
            100 * np.mean([v[0] in (0, v[1]) for v in votes.values()]), 100 * np.mean([g["abnormal"] for g in grp.values()])))
    patients = sorted({i.split("_")[0] for i in grp})
    pidx = {p: n for n, p in enumerate(patients)}
    rng = np.random.default_rng(42)
    W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
                  for _ in range(args.n_boot)]).astype(np.float64)
    SUB = {"all": lambda g: True, "abnormal note": lambda g: g["abnormal"], "normal note": lambda g: not g["abnormal"],
           "device=Optos": lambda g: g["device"] == "Optos", "device=other": lambda g: g["device"] == "other"}

    def agg(lab, ids):  # per-patient (sum, n)
        M = np.zeros((len(patients), 2))
        for i in ids:
            M[pidx[i.split("_")[0]]] += (sim[lab][i], 1)
        return M

    def mean(S):
        with np.errstate(invalid="ignore", divide="ignore"):
            return S[..., 0] / S[..., 1]

    def ci(point, boot):
        return [float(point), float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]

    out = {"n_boot": args.n_boot, "n_patients": len(patients), "scale": "0-100", "runs": {}, "pairs": {}}
    for lab in RUNS:
        r = {"n_exams": len(sim[lab]), "parse_errors": err[lab]}
        for s, keep in SUB.items():
            ids = [i for i in sim[lab] if i in grp and keep(grp[i])]
            M = agg(lab, ids)
            r[s] = ci(mean(M.sum(0)), mean(W @ M)) + [len(ids)]
        out["runs"][lab] = r
        print(f"{lab:40s} n {r['n_exams']} err {r['parse_errors']}  all {r['all'][0]:.1f} ({r['all'][1]:.1f}-{r['all'][2]:.1f})  "
              f"abnormal {r['abnormal note'][0]:.1f}  normal {r['normal note'][0]:.1f}", flush=True)
    for name, b, a in PAIRS:
        p = {}
        for s, keep in SUB.items():
            ids = [i for i in set(sim[a]) & set(sim[b]) if i in grp and keep(grp[i])]
            Ma, Mb = agg(a, ids), agg(b, ids)
            p[s] = ci(mean(Mb.sum(0)) - mean(Ma.sum(0)), mean(W @ Mb) - mean(W @ Ma)) + [len(ids)]
        out["pairs"][name] = p
        print(f"{name:40s} {p['all'][0]:+.1f} ({p['all'][1]:+.1f} to {p['all'][2]:+.1f})", flush=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
