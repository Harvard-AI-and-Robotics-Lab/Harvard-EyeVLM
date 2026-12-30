#!/usr/bin/env python3
"""Table of judge metrics for every verdict file in a judge dir, plus paired bootstrap vs a baseline.
Aggregates only.   python judge_summary.py <judge_dir> --baseline medgemma_4b_A3random_final"""
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from judge_vllm import REGIONS, counts, summarize  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("dir", type=Path); ap.add_argument("--baseline", required=True)
ap.add_argument("--n-boot", type=int, default=1000); args = ap.parse_args()
runs = {}
for f in sorted(args.dir.glob("*.jsonl")):
    recs = {r["id"]: r for r in map(json.loads, f.open())}
    runs[f.stem] = {i: counts(r) for i, r in recs.items() if not r.get("parse_error")}
ids = sorted(set.intersection(*(set(v) for v in runs.values())))
print(f"{len(ids)} exams judged by every model\n")
keys = ("finding_precision", "finding_recall", "finding_f1", "region_score", "overall", "significant_missed", "significant_invented")
print(f"{'model':34}" + "".join(f"{k.replace('finding_', 'find_').replace('significant_', 'sig_'):>12}" for k in keys)
      + "".join(f"{r.split()[-1][:6] + '_sc':>11}" for r in REGIONS))
S = {}
for name, cs in runs.items():
    s = S[name] = summarize([cs[i] for i in ids])
    print(f"{name:34}" + "".join(f"{s[k]:12.3f}" for k in keys) + "".join(f"{s[r]['score']:11.3f}" for r in REGIONS))
print(f"\nPer-region sensitivity / specificity")
for name in runs:
    print(f"{name:34}" + "".join(f"  {r[:10]:>10} {S[name][r]['sensitivity']:.3f}/{S[name][r]['specificity']:.3f}" for r in REGIONS))
rng = random.Random(0); n = len(ids); draws = {k: {m: [] for m in runs if m != args.baseline} for k in ("finding_f1", "overall")}
for _ in range(args.n_boot):
    idx = [ids[rng.randrange(n)] for _ in range(n)]
    base = summarize([runs[args.baseline][i] for i in idx])
    for m in draws["overall"]:
        s = summarize([runs[m][i] for i in idx])
        for k in draws: draws[k][m].append(s[k] - base[k])
print(f"\nPaired bootstrap ({args.n_boot}x) vs {args.baseline}")
for m in draws["overall"]:
    out = []
    for k in draws:
        d = sorted(draws[k][m]); out.append(f"{k} {S[m][k] - S[args.baseline][k]:+.4f} [{d[int(.025*len(d))]:+.4f}, {d[int(.975*len(d))-1]:+.4f}]")
    print(f"  {m:34} " + "   ".join(out))
