#!/usr/bin/env python3
"""Extract the abnormal findings documented in each examination note with a local LLM (gpt-oss-120b, vLLM).
No external API. Step "build": unique note texts for the training images and test exams. Step "run": one shard.
Writes only to the data disk; prints counts only, never text."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("/path/to/fundus_vlm/note_findings")
D = Path("/path/to/fundus_vlm/data")
ALL_CSV = Path("/path/to/Clip_Fundus_224_Final/annotations/all.csv")
REGIONS = ("optic disc", "macula", "retinal vessels", "peripheral retina")
SYSTEM = (
    "You are an ophthalmologist. You are given the fundus examination note for one eye, with up to four fields: "
    "optic disc, macula, retinal vessels, peripheral retina. List every ABNORMAL finding the note documents, by region.\n"
    "Rules:\n"
    "- Use the standard ophthalmic term in lower case, singular where natural, spelled out (e.g. \"epiretinal membrane\", "
    "\"retinal pigment epithelium changes\", \"panretinal photocoagulation scars\").\n"
    "- Drop severity, size, number, laterality, clock hours and quadrants (\"mild temporal pallor\" -> \"optic disc pallor\"; "
    "\"few dot-blot hemorrhages inferiorly\" -> \"dot-blot hemorrhages\").\n"
    "- Keep the anatomical or morphological type when the note gives it (\"peripapillary atrophy\", \"geographic atrophy\", "
    "\"chorioretinal scar\", \"lattice degeneration\", \"glaucomatous cupping\").\n"
    "- Exclude normal statements, negated findings (\"no hemorrhage\"), statements of stability alone (\"stable\", "
    "\"unchanged\") and comments on the quality of the view.\n"
    "- A region with no abnormal finding gets an empty list. Omit regions the note does not document.\n"
    "Reply with one JSON object only: {\"regions\": {\"<region>\": [\"finding\", ...]}}"
)


def stem(x):
    name = Path(str(x)).name
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        if name.lower().endswith(ext): return name[: -len(ext)].lower()
    return name.lower()


def build():
    from faithfulness_judge import render_fields
    from llm_prompting_notes import documented_region_note_fields
    colour = {stem(r[0]) for r in csv.reader((D / "gen_filters/colour_p090_ids.csv").open())}
    train = {stem(r["id"]) for r in csv.DictReader((D / "lf_70_15_15/manifest_train.csv").open())} & colour
    test = {stem(json.loads(l)["id"]) for l in open("/path/to/fundus_vlm/judge/test_exam5000_full/colour_random_final.jsonl")}
    print("train images", len(train), "test exams", len(test), flush=True)
    notes, key2h = {}, {}
    csv.field_size_limit(10**9)
    with ALL_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = stem(row.get("image_name", ""))
            if (k in train or k in test) and k not in key2h:
                t = render_fields(documented_region_note_fields(row))
                if not t: continue
                h = hashlib.sha1(t.encode()).hexdigest()[:20]; notes[h] = t; key2h[k] = h
    with (OUT / "key2note.tsv").open("w") as o:
        for k, h in key2h.items(): o.write(k + "\t" + h + "\t" + ("test" if k in test else "train") + "\n")
    with (OUT / "unique_notes.jsonl").open("w") as o:
        for h, t in notes.items(): o.write(json.dumps({"h": h, "note": t}, ensure_ascii=False) + "\n")
    ntr = sum(k in train for k in key2h)
    print("matched train", ntr, "matched test", len(key2h) - ntr, "unique note texts", len(notes),
          "mean chars", round(sum(map(len, notes.values())) / len(notes)), flush=True)


def parse(text):
    text = text.split("assistantfinal")[-1]
    dec, best, i = json.JSONDecoder(), None, 0
    while (i := text.find("{", i)) >= 0:
        try: obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError: i += 1; continue
        if isinstance(obj, dict) and isinstance(obj.get("regions"), dict): best = obj
        i = end
    if best is None: return None
    out = {}
    for name, v in best["regions"].items():
        n = name.lower()
        key = next((r for r, ws in zip(REGIONS, (("disc", "nerve"), ("macula", "fovea"), ("vessel", "vascular"), ("periph",))) if any(w in n for w in ws)), None)
        if key and isinstance(v, list): out.setdefault(key, []).extend(str(x).strip().lower() for x in v if isinstance(x, (str, int, float)) and str(x).strip())
    return out


def run(shard, nshards, limit, effort):
    rows = [json.loads(l) for l in (OUT / "unique_notes.jsonl").open()]
    rows = [r for j, r in enumerate(rows) if j % nshards == shard]
    f = OUT / (f"findings_{shard}of{nshards}.jsonl" if not limit else f"pilot_{shard}.jsonl")
    done = {json.loads(l)["h"] for l in f.open()} if f.exists() else set()
    todo = [r for r in rows if r["h"] not in done][: limit or None]
    print(f"shard {shard}/{nshards}: {len(todo)} to do, {len(done)} resumed", flush=True)
    if not todo: return
    import time
    from vllm import LLM, SamplingParams
    llm = LLM(model="openai/gpt-oss-120b", tensor_parallel_size=1, gpu_memory_utilization=0.88,
              max_model_len=4096, max_num_seqs=128, max_num_batched_tokens=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1536)
    t0 = time.time(); bad = 0; ntok = 0
    for s in range(0, len(todo), 4000):
        chunk = todo[s:s + 4000]
        outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Fundus examination note:\n" + r["note"]}] for r in chunk],
                        sp, use_tqdm=False, chat_template_kwargs={"reasoning_effort": effort})
        with f.open("a") as o:
            for r, x in zip(chunk, outs):
                v = parse(x.outputs[0].text); bad += v is None; ntok += len(x.outputs[0].token_ids)
                o.write(json.dumps({"h": r["h"], **({"regions": v} if v is not None else {"parse_error": True})}, ensure_ascii=False) + "\n")
        n = s + len(chunk); el = time.time() - t0
        print(f"shard {shard}: {n}/{len(todo)} in {el:.0f}s ({n / el:.1f} notes/s, {ntok / n:.0f} tok/note), parse errors {bad}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["build", "run"]); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    build() if a.step == "build" else run(a.shard, a.nshards, a.limit, a.effort)
