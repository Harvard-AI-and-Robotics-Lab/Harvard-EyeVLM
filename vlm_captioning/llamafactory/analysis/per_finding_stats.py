#!/usr/bin/env python3
"""Per-finding sensitivity / specificity / precision / F1 over the rule-based finding list (same extractors as
rule-based F1), patient-level bootstrap CIs (seed 42). Aggregates only. Two changes to the list for this table:
the status term "stable" is not a finding and is left out, and atrophy is divided into peripapillary / optic disc
atrophy and chorioretinal atrophy by the last anatomical term before the mention (note field as the default).
    python per_finding_stats.py --out <data disk>/paper/per_finding_stats.json"""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_stats import ALL_CSV, RUNS, _stem, extract_caption_entities  # noqa: E402
from llm_prompting_notes import SOURCE_FINDING_PATTERNS, _is_negated, documented_region_note_fields, extract_source_entities  # noqa: E402

ATROPHY = re.compile(r"\batroph\w*\b")
REGION = re.compile(r"\b(?:(optic|disc|disk|nerve|peripapillary|parapapillary|cup)|(macula\w*|fovea\w*|peripher\w*|retina\w*|"
                    r"chorioretinal|choroid\w*|geographic|vessel\w*|arcade\w*|pigment epitheli\w*))\b")
DROP = {"stable", "atrophy"}
SPLIT = ("peripapillary_atrophy", "chorioretinal_atrophy")


def atrophy_labels(text, default):
    """Labels for the non-negated atrophy mentions in `text`; region = last anatomical term before it in the sentence."""
    text, out = (text or "").lower(), set()
    for m in ATROPHY.finditer(text):
        if _is_negated(text, m.start()): continue
        start = max(text.rfind(c, 0, m.start()) for c in ".;\n") + 1
        hits = list(REGION.finditer(text[start:m.start()]))
        out.add(SPLIT[0] if (hits[-1].group(1) if hits else default == "disc") else SPLIT[1])
    return out


def pred_entities(caption):
    return (extract_caption_entities(caption) - DROP) | atrophy_labels(caption, "other")


def source_entities(row):
    ents = set()
    for _prompt, key, value in documented_region_note_fields(row):
        ents |= (extract_source_entities(value) - DROP) | atrophy_labels(value, "disc" if key == "disc" else "other")
    return ents

SEL = ["MedGemma 4B", "MedGemma 1.5 4B", "MedMO 4B", "Gemma 3 4B", "Qwen3-VL 4B", "Qwen3-VL 8B",
       "Zero-shot MedGemma 4B", "Few-shot retrieved k5 MedGemma 4B", "Retrieval nearest report"]
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
LAB = [l for l in dict.fromkeys(l for l, _, _ in SOURCE_FINDING_PATTERNS) if l not in DROP] + list(SPLIT); L = {l: i for i, l in enumerate(LAB)}
preds = {lab: {_stem(r["id"]): pred_entities(r["prediction"]) for r in map(json.loads, RUNS[lab][0].open())} for lab in SEL}
want = set().union(*map(set, preds.values())); src = {}
csv.field_size_limit(10**9)
with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k = _stem(row.get("image_name", ""))
        if k in want and k not in src: src[k] = source_entities(row)
ids = sorted(src); patients = sorted({i.split("_")[0] for i in ids}); pidx = {p: n for n, p in enumerate(patients)}
rng = np.random.default_rng(42)
W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients)) for _ in range(args.n_boot)]).astype(np.float64)
ci = lambda p, b: [round(float(p), 4), round(float(np.nanpercentile(b, 2.5)), 4), round(float(np.nanpercentile(b, 97.5)), 4)]  # noqa: E731
out = {"n_exams": len(ids), "prevalence": {}, "runs": {}}
for lab in SEL:
    M = np.zeros((4, len(patients), len(LAB)))  # pos, tp, neg, tn
    for i in ids:
        if i not in preds[lab]: continue
        p = pidx[i.split("_")[0]]; s = np.zeros(len(LAB), bool); q = np.zeros(len(LAB), bool)
        s[[L[x] for x in src[i]]] = True; q[[L[x] for x in preds[lab][i] if x in L]] = True
        M[0, p] += s; M[1, p] += s & q; M[2, p] += ~s; M[3, p] += ~s & ~q
    def met(S):
        with np.errstate(invalid="ignore", divide="ignore"):
            tp, fn, fp = S[1], S[0] - S[1], S[2] - S[3]
            return {"sensitivity": S[1] / S[0], "specificity": S[3] / S[2], "precision": tp / (tp + fp), "f1": 2 * tp / (2 * tp + fp + fn)}
    pt, bt = met(M.sum(1)), met(np.einsum("bp,kpf->kbf", W, M))
    out["runs"][lab] = {l: {k: ci(pt[k][j], bt[k][:, j]) for k in pt} for j, l in enumerate(LAB)}
    if lab == SEL[0]:
        out["prevalence"] = {l: int(M[0, :, j].sum()) for j, l in enumerate(LAB)}
args.out.write_text(json.dumps(out, indent=1)); print("wrote", args.out)
