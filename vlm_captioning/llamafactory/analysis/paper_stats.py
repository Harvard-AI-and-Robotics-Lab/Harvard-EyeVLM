#!/usr/bin/env python3
"""Paper statistics with patient-level cluster bootstrap (aggregates only).

For every run: judge finding P/R/F1, significant-missed / -invented rates (denominator = all validly graded
exams), regional finding F1, clinical concept F1, BLEU-4/ROUGE-L from the metrics files, each with a 95% CI
from resampling patients (all exams of a sampled patient kept together). Paired differences use the same
patient draws on the exams valid in both runs. Subgroups: sex, age band, race, ethnicity, test device.

    python paper_stats.py --out <data disk>/paper/paper_stats.json [--n-boot 2000]
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/path/to/fundus_project")
REPO = Path(__file__).resolve().parents[2]  # .../vlm_captioning
sys.path[:0] = [str(REPO / "src"), str(REPO / "training/scripts"), str(REPO / "llamafactory"), str(ROOT / "fundus_jobs")]
from evaluate_captioning_metrics import _stem  # noqa: E402
from llm_prompting_notes import extract_caption_entities, source_entities_for_row  # noqa: E402
from judge_vllm import REGIONS, counts  # noqa: E402
from f1_by_demographics import age_band  # noqa: E402

ALL_CSV = ROOT / "Clip_Fundus_224_Final/annotations/all.csv"
P = ROOT / "fundus_vlm/predictions/test_exam5000"
J = ROOT / "fundus_vlm/judge/test_exam5000_full"
RUNS = {  # label: (prediction file, judge file)
    "MedGemma 4B": (P / "finetuned_vislora/medgemma_4b_A3random_final.jsonl", J / "medgemma_4b_A3random_final.jsonl"),
    "Gemma 3 4B": (P / "finetuned_vislora/gemma3_4b_A3r_final.jsonl", J / "gemma3_4b_A3r_final.jsonl"),
    "Qwen3-VL 4B": (P / "finetuned_vislora/qwen3vl_4b_A3r_final.jsonl", J / "qwen3vl_4b_A3r_final.jsonl"),
    "MedMO 4B": (P / "finetuned_vislora/medmo_4b_A3r_fixproc.jsonl", J / "medmo_4b_A3r_fixproc.jsonl"),
    "Qwen3-VL 8B": (P / "finetuned_vislora/qwen3vl_8b_final.jsonl", J / "qwen3vl_8b_final.jsonl"),
    "MedGemma 1.5 4B": (P / "finetuned_vislora/medgemma15_4b_final.jsonl", J / "medgemma15_4b_final.jsonl"),
    "MedGemma 4B +demo": (P / "finetuned_vislora/medgemma_4b_A3r_demographics_final.jsonl", J / "medgemma_4b_A3r_demographics_final.jsonl"),
    "Qwen3-VL 4B +demo": (P / "finetuned_vislora/qwen3vl_4b_A3r_demographics_final.jsonl", J / "qwen3vl_4b_A3r_demographics_final.jsonl"),
    "Gemma 3 4B +demo": (P / "finetuned_final_87/gemma3_4b_demographics.jsonl", J / "gemma3_4b_demographics_87.jsonl"),
    "MedGemma 4B +demo cf": (P / "demographics_cf/medgemma_4b_demographics_cf.jsonl", J / "medgemma_4b_demographics_cf.jsonl"),
    "Qwen3-VL 4B +demo cf": (P / "demographics_cf/qwen3vl_4b_demographics_cf.jsonl", J / "qwen3vl_4b_demographics_cf.jsonl"),
    "MedGemma 4B other image": (P / "image_ablation/medgemma_4b_other_patient.jsonl", J / "medgemma_4b_other_patient.jsonl"),
    "MedGemma 4B black image": (P / "image_ablation/medgemma_4b_blank.jsonl", J / "medgemma_4b_blank.jsonl"),
    "MedGemma 4B Optos-only": (P / "finetuned_vislora/medgemma_4b_A3r_optos_final.jsonl", J / "medgemma_4b_A3r_optos_final.jsonl"),
    "Zero-shot Qwen3-VL 8B": (P / "zeroshot/qwen3vl_8b.jsonl", J / "zeroshot_qwen3vl_8b.jsonl"),
    "Few-shot random k5 Qwen3-VL 8B": (P / "fewshot/qwen3vl_8b_k5_random.jsonl", J / "qwen3vl_8b_k5_random.jsonl"),
    "Few-shot retrieved k5 Qwen3-VL 8B": (P / "fewshot/qwen3vl_8b_k5_retrieved.jsonl", J / "qwen3vl_8b_k5_retrieved.jsonl"),
    "Retrieval nearest report": (P / "fewshot/retrieval_nn.jsonl", J / "retrieval_nn.jsonl"),
    "All-normal template": (P / "baseline_mode_caption.jsonl", J / "all_normal_template.jsonl"),
    "Zero-shot MedGemma 4B": (P / "zeroshot/medgemma_4b.jsonl", J / "zeroshot_medgemma_4b.jsonl"),
    "Zero-shot MedGemma 1.5 4B": (P / "zeroshot/medgemma15_4b.jsonl", J / "zeroshot_medgemma15_4b.jsonl"),
    "Zero-shot Gemma 3 4B": (P / "zeroshot/gemma3_4b.jsonl", J / "zeroshot_gemma3_4b.jsonl"),
    "Zero-shot Qwen3-VL 4B": (P / "zeroshot/qwen3vl_4b.jsonl", J / "zeroshot_qwen3vl_4b.jsonl"),
    "Few-shot random k5 MedGemma 4B": (P / "fewshot/medgemma_4b_k5_random.jsonl", J / "fewshot_medgemma_4b_k5_random.jsonl"),
    "Few-shot retrieved k5 MedGemma 4B": (P / "fewshot/medgemma_4b_k5_retrieved.jsonl", J / "fewshot_medgemma_4b_k5_retrieved.jsonl"),
    "MedGemma 4B LM only": (P / "finetuned/medgemma_4b.jsonl", J / "medgemma_4b_lm_only.jsonl"),
    "MedGemma 4B LM + vision, no projector": (P / "finetuned_vislora/medgemma_4b_ckpt2984.jsonl", J / "medgemma_4b_vislora_noproj.jsonl"),
    "Gemma 3 4B other image": (P / "image_ablation/gemma3_4b_other_patient.jsonl", J / "gemma3_4b_other_patient.jsonl"),
    "Qwen3-VL 4B other image": (P / "image_ablation/qwen3vl_4b_other_patient.jsonl", J / "qwen3vl_4b_other_patient.jsonl"),
}
PAIRS = [  # (label, B, A): B minus A
    ("Gemma 3 − MedGemma", "Gemma 3 4B", "MedGemma 4B"),
    ("Qwen3-VL 4B − MedGemma", "Qwen3-VL 4B", "MedGemma 4B"),
    ("MedMO − MedGemma", "MedMO 4B", "MedGemma 4B"),
    ("Qwen3-VL 8B − MedGemma", "Qwen3-VL 8B", "MedGemma 4B"),
    ("Qwen3-VL 8B − Qwen3-VL 4B", "Qwen3-VL 8B", "Qwen3-VL 4B"),
    ("MedGemma 1.5 − MedGemma", "MedGemma 1.5 4B", "MedGemma 4B"),
    ("MedGemma demo − none", "MedGemma 4B +demo", "MedGemma 4B"),
    ("Qwen3-VL 4B demo − none", "Qwen3-VL 4B +demo", "Qwen3-VL 4B"),
    ("Gemma 3 demo − none", "Gemma 3 4B +demo", "Gemma 3 4B"),
    ("MedGemma cf − own demo", "MedGemma 4B +demo cf", "MedGemma 4B +demo"),
    ("Qwen3-VL 4B cf − own demo", "Qwen3-VL 4B +demo cf", "Qwen3-VL 4B +demo"),
    ("MedGemma other image − own", "MedGemma 4B other image", "MedGemma 4B"),
    ("MedGemma black image − own", "MedGemma 4B black image", "MedGemma 4B"),
    ("Optos-only − all devices", "MedGemma 4B Optos-only", "MedGemma 4B"),
    ("Few-shot retrieved − random", "Few-shot retrieved k5 Qwen3-VL 8B", "Few-shot random k5 Qwen3-VL 8B"),
    ("Retrieval − few-shot retrieved", "Retrieval nearest report", "Few-shot retrieved k5 Qwen3-VL 8B"),
    ("MedGemma − retrieval", "MedGemma 4B", "Retrieval nearest report"),
    ("MG few-shot retrieved − random", "Few-shot retrieved k5 MedGemma 4B", "Few-shot random k5 MedGemma 4B"),
    ("Retrieval − MG few-shot retrieved", "Retrieval nearest report", "Few-shot retrieved k5 MedGemma 4B"),
    ("MG few-shot retrieved − MG zero-shot", "Few-shot retrieved k5 MedGemma 4B", "Zero-shot MedGemma 4B"),
    ("Zero-shot Gemma 3 − MedGemma", "Zero-shot Gemma 3 4B", "Zero-shot MedGemma 4B"),
    ("Gemma 3 other image − own", "Gemma 3 4B other image", "Gemma 3 4B"),
    ("Qwen3-VL 4B other image − own", "Qwen3-VL 4B other image", "Qwen3-VL 4B"),
    ("MG LM only − reference", "MedGemma 4B LM only", "MedGemma 4B"),
    ("MG no projector − reference", "MedGemma 4B LM + vision, no projector", "MedGemma 4B"),
]
SUBGROUP_RUNS = ["MedGemma 4B", "MedGemma 4B +demo", "Qwen3-VL 4B", "Qwen3-VL 4B +demo", "Gemma 3 4B", "Gemma 3 4B +demo",
                 "MedGemma 4B Optos-only"]
# exam-level column layout
COLS = ["covered", "note", "supported", "report", "sig_missed", "sig_invented", "n", "tp", "fp", "fn"]
for r in REGIONS:
    COLS += [f"{r}|covered", f"{r}|note", f"{r}|supported", f"{r}|report"]
C = {c: i for i, c in enumerate(COLS)}


def f1v(p, r):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(p + r > 0, 2 * p * r / (p + r), 0.0)


def metrics(S):
    """S: (..., len(COLS)) summed counts -> dict of arrays."""
    g = lambda k: S[..., C[k]]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = g("supported") / g("report"), g("covered") / g("note")
        cp, cr = g("tp") / (g("tp") + g("fp")), g("tp") / (g("tp") + g("fn"))
        out = {"finding_precision": p, "finding_recall": r, "finding_f1": f1v(np.nan_to_num(p), np.nan_to_num(r)),
               "sig_missed": g("sig_missed") / g("n"), "sig_invented": g("sig_invented") / g("n"),
               "clinical_f1": f1v(np.nan_to_num(cp), np.nan_to_num(cr))}
        for reg in REGIONS:
            rp, rr = g(f"{reg}|supported") / g(f"{reg}|report"), g(f"{reg}|covered") / g(f"{reg}|note")
            out[f"{reg}|precision"], out[f"{reg}|recall"] = rp, rr
            out[f"{reg}|f1"] = f1v(np.nan_to_num(rp), np.nan_to_num(rr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    preds, verd = {}, {}
    for lab, (pf, jf) in RUNS.items():
        preds[lab] = {_stem(r["id"]): r["prediction"] for r in map(json.loads, pf.open())}
        verd[lab] = {_stem(r["id"]): r for r in map(json.loads, jf.open())}
    want = set().union(*map(set, verd.values()))
    src, grp = {}, {}
    csv.field_size_limit(10**9)
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = _stem(row.get("image_name", ""))
            if k in want and k not in src:
                src[k] = source_entities_for_row(row)
                m = f"{row.get('DICOM_manufacturer', '')} {row.get('HRM_Manufacturer', '')}".lower()
                sex = {"1": "male", "1.0": "male", "True": "male", "0": "female", "0.0": "female", "False": "female"}.get(row.get("demo_male", ""), "unknown")
                grp[k] = {"sex": sex, "age": age_band(row.get("demo_dob", ""), row.get("image_name", "")),
                          "race": row.get("race", "") or "unknown", "ethnicity": row.get("hispanic", "") or "unknown",
                          "device": "Optos" if "optos" in m else ("unknown" if not m.strip() else "other")}
    patients = sorted({i.split("_")[0] for i in src})
    pidx = {p: n for n, p in enumerate(patients)}
    rng = np.random.default_rng(42)
    W = np.stack([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
                  for _ in range(args.n_boot)]).astype(np.float32)  # same patient draws for every run

    rows = {}
    for lab in RUNS:
        d = {}
        for i, v in verd[lab].items():
            if v.get("parse_error") or i not in src or i not in preds[lab]:
                continue
            c = counts(v)
            x = np.zeros(len(COLS), np.float32)
            x[[C["covered"], C["note"], C["supported"], C["report"], C["sig_missed"], C["sig_invented"], C["n"]]] = [
                c["covered"], c["note_findings"], c["supported"], c["report_findings"], c["sig_missed"], c["sig_invented"], 1]
            pe = extract_caption_entities(preds[lab][i])
            x[[C["tp"], C["fp"], C["fn"]]] = [len(pe & src[i]), len(pe - src[i]), len(src[i] - pe)]
            for reg, rc in c["regions"].items():
                for k, kk in (("covered", "covered"), ("note", "note_findings"), ("supported", "supported"), ("report", "report_findings")):
                    x[C[f"{reg}|{k}"]] = rc[kk]
            d[i] = x
        rows[lab] = d
        print(f"{lab}: {len(d)} valid exams", flush=True)

    def per_patient(lab, ids):
        M = np.zeros((len(patients), len(COLS)), np.float32)
        for i in ids:
            M[pidx[i.split("_")[0]]] += rows[lab][i]
        return M

    def est(lab, ids):
        M = per_patient(lab, ids)
        point, boot = metrics(M.sum(0)), metrics(W @ M)
        return {k: [float(point[k]), float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))]
                for k in point}, M

    out = {"n_boot": args.n_boot, "n_patients": len(patients), "runs": {}, "pairs": {}, "subgroups": {}}
    for lab in RUNS:
        ids = sorted(rows[lab])
        out["runs"][lab], _ = est(lab, ids)
        out["runs"][lab]["n_exams"] = len(ids)
        mf = Path(str(RUNS[lab][0]).replace(".jsonl", ".metrics.json"))
        if mf.exists():
            m = json.loads(mf.read_text())
            out["runs"][lab]["bleu_4"], out["runs"][lab]["rouge_l"] = m.get("bleu_4"), m.get("rouge_l")
    for name, b, a in PAIRS:
        ids = sorted(set(rows[a]) & set(rows[b]))
        Ma, Mb = per_patient(a, ids), per_patient(b, ids)
        pa, pb, ba, bb = metrics(Ma.sum(0)), metrics(Mb.sum(0)), metrics(W @ Ma), metrics(W @ Mb)
        out["pairs"][name] = {"n_exams": len(ids), **{k: [float(pb[k] - pa[k]), float(np.nanpercentile(bb[k] - ba[k], 2.5)),
                                                          float(np.nanpercentile(bb[k] - ba[k], 97.5))]
                                                      for k in ("finding_f1", "clinical_f1", "sig_missed", "sig_invented")}}
        # by test device
        for dev in ("Optos", "other"):
            di = [i for i in ids if grp[i]["device"] == dev]
            Ma, Mb = per_patient(a, di), per_patient(b, di)
            pa, pb, ba, bb = metrics(Ma.sum(0)), metrics(Mb.sum(0)), metrics(W @ Ma), metrics(W @ Mb)
            out["pairs"][name][f"device={dev}"] = {"n_exams": len(di), **{k: [float(pa[k]), float(pb[k]), float(pb[k] - pa[k]),
                                                   float(np.nanpercentile(bb[k] - ba[k], 2.5)), float(np.nanpercentile(bb[k] - ba[k], 97.5))]
                                                   for k in ("finding_f1", "clinical_f1")}}
    for lab in SUBGROUP_RUNS:
        res = {}
        for field in ("sex", "age", "race", "ethnicity", "device"):
            by = defaultdict(list)
            for i in rows[lab]:
                by[grp[i][field]].append(i)
            for val, ids in sorted(by.items(), key=lambda kv: -len(kv[1])):
                if len(ids) < 50:
                    continue  # small cells hidden
                e, _ = est(lab, ids)
                res[f"{field}={val}"] = {"n_exams": len(ids), "n_patients": len({i.split('_')[0] for i in ids}),
                                         "finding_f1": e["finding_f1"], "clinical_f1": e["clinical_f1"]}
        out["subgroups"][lab] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
