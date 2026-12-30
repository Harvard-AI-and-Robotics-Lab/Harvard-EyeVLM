#!/usr/bin/env python3
"""LLM-as-judge for generated fundus reports: a local judge (default gpt-oss-120b, vLLM) grades each
report against the SOURCE exam note, region by region. No external API - the notes are PHI.

    python vlm_captioning/llamafactory/judge_vllm.py --out <data disk>/judge/test_exam5000 \
        --pred earlier=<pred dir>/finetuned_earlier/medgemma_4b_it.jsonl --pred run3=... --n 200 --shuffle-control earlier

The note documents up to four regions (optic disc, macula, retinal vessels, peripheral retina). For
each documented region the judge gives the note's and the report's status (normal / abnormal / not
mentioned), the note's abnormal findings (covered or missed by the report), the report's abnormal
findings (supported / contradicted / unsupported) and a 0-2 region score. It also gives a 1-5 overall
score and two significant-error flags. Rates are computed here from those labels:
    per region: abnormal sensitivity / specificity, mention rate, finding recall / precision, mean score
    overall:    pooled finding precision / recall / F1, mean region score, overall score, error rates
Normal statements are judged through the region status, so they do not dilute finding precision.
Every model is judged on the same seeded sample of exams. --shuffle-control <name> also judges that
model's reports against the notes of other exams (a sanity check: scores must drop).
Writes <out>/<name>.jsonl (verdicts) and <out>/summary.json; prints aggregates only, never text.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from faithfulness_judge import render_fields  # noqa: E402
from llm_prompting_notes import documented_region_note_fields  # noqa: E402

ALL_CSV = Path("/path/to/Clip_Fundus_224_Final/annotations/all.csv")
REGIONS = ("optic disc", "macula", "retinal vessels", "peripheral retina")

SYSTEM = (
    "You are an ophthalmologist grading a generated fundus photograph report against the exam note written by "
    "the examining clinician. The note is ground truth. The note documents up to four regions: optic disc, macula, "
    "retinal vessels, peripheral retina.\n"
    "For EACH region documented in the note:\n"
    '- "note": "normal" or "abnormal" (abnormal = any pathological finding; negated findings such as '
    '"no hemorrhage" are normal).\n'
    '- "report": what the report says about this region: "normal", "abnormal" or "not mentioned". A blanket '
    'statement such as "otherwise normal fundus" counts as normal for every region it covers.\n'
    '- "note_findings": each abnormal finding the note documents in this region, with "covered": true if the '
    "report states it (wording may differ, severity must not conflict), else false.\n"
    '- "report_findings": each abnormal finding the report states in this region, with "label": "supported" '
    '(in the note), "contradicted" (conflicts with the note: wrong finding, severity, eye or location, or the note '
    'calls the region normal), or "unsupported" (not in the note and not contradicted by it).\n'
    '- "score": 2 = status and findings correct; 1 = partly correct (status right but findings missing, wrong or '
    "extra); 0 = wrong status (abnormal called normal or vice versa) or region not mentioned when abnormal.\n"
    'Put abnormal findings the report states for a region the note does not document in "other_findings".\n'
    'Then "significant_missed": true if the report misses a finding that changes diagnosis or management '
    '(e.g. diabetic retinopathy, neovascularization, retinal detachment or tear, macular edema, choroidal '
    'neovascularization, papilledema, glaucomatous cupping, vein or artery occlusion); "significant_invented": '
    'true if it states such a finding that the note does not support; "overall": 1-5 (5 = clinically equivalent '
    "to the note, 4 = minor omissions or wording, 3 = some clinically relevant findings missed or wrong, "
    "2 = most findings missed or wrong, 1 = unrelated or dangerously wrong).\n"
    "Use short phrases for findings. Reply with one JSON object only:\n"
    '{"regions": {"<region>": {"note": "...", "report": "...", "note_findings": [{"finding": "...", "covered": true}], '
    '"report_findings": [{"finding": "...", "label": "..."}], "score": 0}}, "other_findings": ["..."], '
    '"significant_missed": false, "significant_invented": false, "overall": 3}'
)


def stem(x) -> str:  # same key as evaluate_captioning_metrics._stem
    name = Path(str(x)).name
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            return name[: -len(ext)].lower()
    return name.lower()


def region_key(name: str) -> str | None:
    n = name.lower()
    for r, words in zip(REGIONS, (("disc", "nerve"), ("macula", "fovea"), ("vessel", "vascular"), ("periph",))):
        if any(w in n for w in words):
            return r
    return None


def parse(text: str) -> dict | None:
    """The last JSON object with a "regions" key (gpt-oss may leave analysis text before it), normalised."""
    text = text.split("assistantfinal")[-1]
    dec, best, i = json.JSONDecoder(), None, 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("regions"), dict):
            best = obj
        i = end
    if best is None:
        return None
    regions = {}
    for name, r in best["regions"].items():
        key = region_key(name)
        if key is None or not isinstance(r, dict):
            continue
        nf = [f for f in r.get("note_findings") or [] if isinstance(f, dict)]
        rf = [f for f in r.get("report_findings") or [] if isinstance(f, dict)]
        try:
            score = max(0, min(2, int(r.get("score"))))
        except (TypeError, ValueError):
            score = None
        regions[key] = {
            "note": str(r.get("note", "")).lower(),
            "report": str(r.get("report", "")).lower(),
            "note_findings": [{"finding": str(f.get("finding", "")), "covered": bool(f.get("covered"))} for f in nf],
            "report_findings": [{"finding": str(f.get("finding", "")), "label": str(f.get("label", "")).lower()} for f in rf],
            "score": score,
        }
    try:
        overall = max(1, min(5, int(best.get("overall"))))
    except (TypeError, ValueError):
        overall = None
    other = best.get("other_findings") or []
    return {"regions": regions, "other_findings": [str(x) for x in other] if isinstance(other, list) else [str(other)],
            "significant_missed": bool(best.get("significant_missed")),
            "significant_invented": bool(best.get("significant_invented")), "overall": overall}


def counts(v: dict) -> dict:
    """Per-exam counts; every summary rate is a ratio of sums of these, so exam-level bootstrap is exact."""
    c = {"covered": 0, "note_findings": 0, "supported": 0, "report_findings": len(v["other_findings"]),
         "contradicted": 0, "unsupported": len(v["other_findings"]), "overall": v["overall"],
         "sig_missed": float(v["significant_missed"]), "sig_invented": float(v["significant_invented"]),
         "region_scores": [], "regions": {}}
    for name, r in v["regions"].items():
        abnormal = r["note"].startswith("abn")
        said_abn, said = r["report"].startswith("abn"), not r["report"].startswith("not")
        cov = sum(f["covered"] for f in r["note_findings"])
        lab = [f["label"] for f in r["report_findings"]]
        c["covered"] += cov
        c["note_findings"] += len(r["note_findings"])
        c["supported"] += lab.count("supported")
        c["contradicted"] += lab.count("contradicted")
        c["unsupported"] += lab.count("unsupported")
        c["report_findings"] += len(lab)
        if r["score"] is not None:
            c["region_scores"].append(r["score"])
        c["regions"][name] = {"abnormal": abnormal, "said_abn": said_abn, "said": said, "score": r["score"],
                              "covered": cov, "note_findings": len(r["note_findings"]),
                              "supported": lab.count("supported"), "report_findings": len(lab)}
    return c


def summarize(cs: list[dict]) -> dict:
    """Point estimates for one model from per-exam counts."""
    def ratio(a, b):
        return a / b if b else None

    tot = lambda k: sum(c[k] for c in cs)  # noqa: E731
    p, r = ratio(tot("supported"), tot("report_findings")), ratio(tot("covered"), tot("note_findings"))
    out = {"finding_precision": p, "finding_recall": r,
           "finding_f1": 2 * p * r / (p + r) if p and r else 0.0,
           "contradicted_per_exam": tot("contradicted") / len(cs), "unsupported_per_exam": tot("unsupported") / len(cs),
           "region_score": ratio(sum(sum(c["region_scores"]) for c in cs), sum(len(c["region_scores"]) for c in cs)),
           "overall": ratio(sum(c["overall"] for c in cs if c["overall"]), sum(1 for c in cs if c["overall"])),
           "significant_missed": tot("sig_missed") / len(cs), "significant_invented": tot("sig_invented") / len(cs)}
    for name in REGIONS:
        rs = [c["regions"][name] for c in cs if name in c["regions"]]
        abn, nor = [x for x in rs if x["abnormal"]], [x for x in rs if not x["abnormal"]]
        out[name] = {
            "n": len(rs), "abnormal": len(abn),
            "sensitivity": ratio(sum(x["said_abn"] for x in abn), len(abn)),  # abnormal region called abnormal
            "specificity": ratio(sum(not x["said_abn"] for x in nor), len(nor)),  # normal region not called abnormal
            "mention_rate": ratio(sum(x["said"] for x in rs), len(rs)),
            "finding_recall": ratio(sum(x["covered"] for x in rs), sum(x["note_findings"] for x in rs)),
            "finding_precision": ratio(sum(x["supported"] for x in rs), sum(x["report_findings"] for x in rs)),
            "score": ratio(sum(x["score"] for x in rs if x["score"] is not None), sum(x["score"] is not None for x in rs)),
        }
    return out


def bootstrap_ci(cs: list[dict], n_boot: int = 1000) -> dict:
    """95% CIs over exams for the headline numbers."""
    rng, keys = random.Random(0), ("finding_precision", "finding_recall", "finding_f1", "region_score", "overall",
                                   "significant_missed", "significant_invented")
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        s = summarize([cs[rng.randrange(len(cs))] for _ in cs])
        for k in keys:
            if s[k] is not None:
                draws[k].append(s[k])
    return {k: [round(sorted(v)[int(0.025 * len(v))], 4), round(sorted(v)[int(0.975 * len(v)) - 1], 4)]
            for k, v in draws.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help="name=predictions.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=0, help="exams to judge (0 = all shared by every --pred)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle-control", default="", help="also judge this --pred name against shuffled notes")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--enforce-eager", action="store_true", help="skip CUDA graphs (saves a few GB on shared cards)")
    args = ap.parse_args()

    preds = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        preds[name] = {stem(r["id"]): r["prediction"] for r in map(json.loads, open(path)) if r.get("id")}
    ids = sorted(set.intersection(*(set(p) for p in preds.values())))
    if args.n and args.n < len(ids):
        ids = sorted(random.Random(args.seed).sample(ids, args.n))

    notes, wanted = {}, set(ids)
    csv.field_size_limit(10**9)
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = stem(row.get("image_name", ""))
            if k in wanted and k not in notes:
                notes[k] = render_fields(documented_region_note_fields(row))
    ids = [i for i in ids if notes.get(i)]
    print(f"{len(ids)} exams x {len(preds)} models", flush=True)

    jobs = [(name, i, notes[i], p[i]) for name, p in preds.items() for i in ids]
    if args.shuffle_control:
        perm = ids[1:] + ids[:1]  # each report paired with another exam's note
        jobs += [(f"{args.shuffle_control}_shuffled", i, notes[j], preds[args.shuffle_control][i]) for i, j in zip(ids, perm)]

    args.out.mkdir(parents=True, exist_ok=True)
    done = {}
    for name in {j[0] for j in jobs}:
        f = args.out / f"{name}.jsonl"
        done[name] = {r["id"]: r for r in map(json.loads, f.open())} if f.exists() else {}
    todo = [j for j in jobs if j[1] not in done[j[0]]]
    print(f"{len(todo)} to judge ({len(jobs) - len(todo)} resumed)", flush=True)

    if todo:
        from vllm import LLM, SamplingParams

        llm = LLM(model=args.model, tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=8192, max_num_seqs=args.max_num_seqs, max_num_batched_tokens=4096,
                  enforce_eager=args.enforce_eager)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        convs = [[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Exam note (ground truth):\n{note}\n\nGenerated report:\n{report}"}]
                 for _, _, note, report in todo]
        for start in range(0, len(todo), 2000):  # write in chunks so a crash keeps finished verdicts
            outs = llm.chat(convs[start:start + 2000], sp, use_tqdm=True,
                            chat_template_kwargs={"reasoning_effort": args.reasoning_effort})
            files = {}
            for (name, i, _, _), o in zip(todo[start:start + 2000], outs):
                v = parse(o.outputs[0].text)
                rec = {"id": i, **(v or {"parse_error": True})}
                done[name][i] = rec
                files.setdefault(name, []).append(json.dumps(rec, ensure_ascii=False) + "\n")
            for name, lines in files.items():
                with (args.out / f"{name}.jsonl").open("a") as f:
                    f.writelines(lines)

    summary = {}
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else "  -  "  # noqa: E731
    for name, recs in sorted(done.items()):
        cs = [counts(r) for r in recs.values() if not r.get("parse_error")]
        s = {"n": len(recs), "parse_errors": len(recs) - len(cs), **summarize(cs), "ci95": bootstrap_ci(cs)}
        summary[name] = s
        print(f"{name:24s} n {s['n']:5d} err {s['parse_errors']:3d}  finding P {fmt(s['finding_precision'])} "
              f"R {fmt(s['finding_recall'])} F1 {fmt(s['finding_f1'])}  region {fmt(s['region_score'])}/2  "
              f"overall {fmt(s['overall'])}/5  sig_missed {fmt(s['significant_missed'])}  "
              f"sig_invented {fmt(s['significant_invented'])}", flush=True)
        for r in REGIONS:
            x = s[r]
            print(f"    {r:18s} n {x['n']:5d} abn {x['abnormal']:4d}  sens {fmt(x['sensitivity'])}  "
                  f"spec {fmt(x['specificity'])}  mention {fmt(x['mention_rate'])}  recall {fmt(x['finding_recall'])}  "
                  f"precision {fmt(x['finding_precision'])}  score {fmt(x['score'])}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
