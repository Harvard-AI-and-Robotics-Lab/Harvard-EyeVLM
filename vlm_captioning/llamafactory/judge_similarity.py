#!/usr/bin/env python3
"""LLM-graded similarity: a local judge (gpt-oss-120b, vLLM) rates how similar the abnormal findings of a generated
fundus report are to those of the source exam note, on a 0-100 scale (normal statements earn no credit). No external API - the notes are PHI.

    python judge_similarity.py --out <data disk>/judge/similarity_exam5000 --pred name=preds.jsonl [...]

One vLLM engine per process; all --pred files are judged in one pass. Resume-safe: <out>/<name>.jsonl holds
{"id", "similarity"} (or "parse_error"). Prints aggregates only, never text.
"""
import argparse, csv, json, os, re, sys
from pathlib import Path

ROOT = Path("/path/to/fundus_project")
REPO = Path(os.environ.get("VLM_REPO", Path(__file__).resolve().parents[1]))  # .../vlm_captioning
sys.path[:0] = [str(REPO / "src"), str(REPO / "llamafactory")]
from faithfulness_judge import render_fields  # noqa: E402
from llm_prompting_notes import documented_region_note_fields  # noqa: E402
from judge_vllm import stem  # noqa: E402

ALL_CSV = Path(os.environ.get("ALL_CSV", ROOT / "Clip_Fundus_224_Final/annotations/all.csv"))

SYSTEM = (
    "You are an ophthalmologist comparing a generated fundus photograph report with the exam note written by the "
    "examining clinician. The note is ground truth. Rate how similar the ABNORMAL findings of the two are, on a scale "
    "from 0 to 100.\n"
    "Consider only abnormal (pathological) findings: what they are, where they are (optic disc, macula, retinal "
    "vessels, peripheral retina), their severity and laterality. Ignore wording, style, ordering and length. Normal "
    "statements and negated findings (such as \"no hemorrhage\") earn no credit: agreeing that a region is normal "
    "does not raise the score.\n"
    "Anchors: 100 = the same abnormal findings; 75 = most abnormal findings match, with minor omissions, additions or "
    "differences in severity or location; 50 = about half of the abnormal findings match; 25 = only a few match; "
    "0 = no abnormal finding in common. If the note documents abnormal findings and the report describes none, the "
    "score is 0. If the note documents no abnormal finding, the score is 100 when the report also describes none and "
    "0 when the report describes any.\n"
    'Reply with one JSON object only: {"note_abnormal": true or false, "similarity": <integer 0-100>}'
)


def parse(text: str):
    text = text.split("assistantfinal")[-1]
    m = re.findall(r'"similarity"\s*:\s*(\d+(?:\.\d+)?)', text)
    if not m:
        return None
    a = re.findall(r'"note_abnormal"\s*:\s*(true|false)', text.lower())
    return max(0.0, min(100.0, float(m[-1]))), (a[-1] == "true" if a else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--n", type=int, default=0, help="smoke test: first n exams (sorted) per file")
    args = ap.parse_args()

    preds = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        preds[name] = {stem(r["id"]): r["prediction"] for r in map(json.loads, open(path)) if r.get("id")}
        if args.n:
            preds[name] = {k: preds[name][k] for k in sorted(preds[name])[:args.n]}
    wanted = set().union(*preds.values())
    notes = {}
    csv.field_size_limit(10**9)
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = stem(row.get("image_name", ""))
            if k in wanted and k not in notes:
                notes[k] = render_fields(documented_region_note_fields(row))

    args.out.mkdir(parents=True, exist_ok=True)
    done = {}
    for name in preds:
        f = args.out / f"{name}.jsonl"
        done[name] = {r["id"]: r for r in map(json.loads, f.open())} if f.exists() else {}
    todo = [(n, i, notes[i], p[i]) for n, p in preds.items() for i in sorted(p) if notes.get(i) and i not in done[n]]
    print(f"{len(preds)} files, {len(todo)} to judge", flush=True)

    if todo:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=8192,
                  max_num_seqs=args.max_num_seqs, max_num_batched_tokens=8192)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        convs = [[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Exam note (ground truth):\n{note}\n\nGenerated report:\n{rep}"}]
                 for _, _, note, rep in todo]
        for s in range(0, len(todo), 5000):
            outs = llm.chat(convs[s:s + 5000], sp, use_tqdm=False,
                            chat_template_kwargs={"reasoning_effort": args.reasoning_effort})
            files = {}
            for (name, i, _, _), o in zip(todo[s:s + 5000], outs):
                v = parse(o.outputs[0].text)
                rec = {"id": i, "similarity": v[0], "note_abnormal": v[1]} if v is not None else {"id": i, "parse_error": True}
                done[name][i] = rec
                files.setdefault(name, []).append(json.dumps(rec) + "\n")
            for name, lines in files.items():
                with (args.out / f"{name}.jsonl").open("a") as f:
                    f.writelines(lines)
            print(f"{min(s + 5000, len(todo))}/{len(todo)}", flush=True)

    for name, recs in done.items():
        v = [r["similarity"] for r in recs.values() if "similarity" in r]
        print(f"{name:45s} n {len(recs):5d} err {len(recs) - len(v):3d} mean {sum(v) / max(len(v), 1):.1f}", flush=True)


if __name__ == "__main__":
    main()
