#!/usr/bin/env python3
"""Map each distinct extracted finding term to one standard category with the local LLM (gpt-oss-120b), then count
categories per training image and test exam. Aggregates only; no note text is read here."""
import json, collections, glob, sys
O = "/path/to/fundus_vlm/note_findings/"
CATS = [
 "peripapillary atrophy", "optic disc pallor or optic atrophy", "optic disc cupping or rim thinning", "tilted or anomalous optic disc",
 "optic disc edema or elevation", "optic disc hemorrhage", "optic disc drusen",
 "drusen", "epiretinal membrane", "retinal pigment epithelium or pigmentary changes", "geographic, macular or chorioretinal atrophy",
 "retinal hemorrhage (intraretinal, dot-blot or flame)", "microaneurysms", "hard exudates", "cotton-wool spots",
 "macular edema or thickening", "subretinal or intraretinal fluid", "pigment epithelial detachment", "macular hole",
 "choroidal neovascularization, subretinal fibrosis or disciform scar", "subretinal hemorrhage", "preretinal or vitreous hemorrhage",
 "retinal or optic disc neovascularization", "chorioretinal scar", "laser or cryotherapy scars (including panretinal photocoagulation)",
 "vascular attenuation or arteriolar narrowing", "vascular tortuosity or dilation", "arteriovenous nicking", "vascular sheathing or sclerosis",
 "venous beading or intraretinal microvascular abnormalities", "retinal vascular occlusion", "collateral or shunt vessels",
 "lattice degeneration", "retinal tear, hole or break", "retinal detachment", "retinoschisis", "white without pressure",
 "cobblestone (paving stone) degeneration", "reticular or other peripheral degeneration", "bone spicule pigmentation",
 "scleral buckle or other surgical changes (retinectomy, retinotomy, silicone oil)", "proliferative vitreoretinopathy, fibrosis or traction",
 "choroidal nevus", "choroidal melanoma or other tumor", "congenital hypertrophy of the retinal pigment epithelium",
 "choroidal or pigmented lesion, unspecified", "vitreous opacity, vitreous degeneration or posterior vitreous detachment",
 "myopic changes (staphyloma, tessellation, lacquer cracks)", "retinal whitening or ischemia", "other abnormal finding", "not an abnormal finding",
]
SYSTEM = ("You are an ophthalmologist standardizing fundus finding terms. You are given the fundus region and a finding term extracted "
          "from an examination note. Choose the ONE category from the list that best fits. Use \"other abnormal finding\" only when "
          "no category fits, and \"not an abnormal finding\" for normal statements, statements of stability or comments on view quality.\n"
          "Categories:\n" + "\n".join("- " + c for c in CATS) + "\nReply with one JSON object only: {\"category\": \"<exact category text>\"}")


def classify():
    D = json.load(open(O + "distinct_counts.json"))
    from vllm import LLM, SamplingParams
    llm = LLM(model="openai/gpt-oss-120b", tensor_parallel_size=1, gpu_memory_utilization=0.88,
              max_model_len=4096, max_num_seqs=128, max_num_batched_tokens=4096, enforce_eager=True)
    outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Region: {g}\nFinding term: {x}"}] for g, x, _, _ in D],
                    SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False, chat_template_kwargs={"reasoning_effort": "low"})
    m, bad = {}, 0
    for (g, x, _, _), o in zip(D, outs):
        t = o.outputs[0].text.split("assistantfinal")[-1]; c = None
        try: c = json.loads(t[t.index("{"): t.rindex("}") + 1]).get("category")
        except Exception: pass
        if c not in CATS: bad += 1; c = "other abnormal finding"
        m[g + "|" + x] = c
    json.dump(m, open(O + "term2cat.json", "w"), indent=0); print("classified", len(m), "invalid replies", bad, flush=True)


def table():
    m = json.load(open(O + "term2cat.json")); F = {}
    for f in glob.glob(O + "findings_*of6.jsonl"):
        for l in open(f):
            r = json.loads(l); F[r["h"]] = r.get("regions") or {}
    N = collections.Counter(); C = {"train": collections.Counter(), "test": collections.Counter()}; abn = collections.Counter(); nf = collections.Counter()
    for l in open(O + "key2note.tsv"):
        k, h, s = l.rstrip("\n").split("\t"); N[s] += 1
        cs = {m.get(g + "|" + x, "other abnormal finding") for g, v in F.get(h, {}).items() for x in v} - {"not an abnormal finding"}
        C[s].update(cs); abn[s] += bool(cs); nf[s] += len(cs)
    res = {"n": dict(N), "any_abnormal": dict(abn), "mean_categories": {s: nf[s] / N[s] for s in N},
           "categories": {c: {s: C[s][c] for s in N} for c in CATS if c != "not an abnormal finding"}}
    json.dump(res, open(O + "finding_table.json", "w"), indent=1)
    ex = collections.defaultdict(list)
    for g, x, v, _ in json.load(open(O + "distinct_counts.json")): ex[m[g + "|" + x]].append((v, g, x))
    with open(O + "term2cat_review.tsv", "w") as o:
        o.write("category\tregion\tterm\timages\n")
        for c in CATS:
            for v, g, x in sorted(ex[c], reverse=True)[:60]: o.write(f"{c}\t{g}\t{x}\t{v}\n")
    print(json.dumps({k: res[k] for k in ("n", "any_abnormal", "mean_categories")}))
    for c, d in sorted(res["categories"].items(), key=lambda kv: -kv[1]["train"]):
        print(f"{d['train']}\t{100 * d['train'] / N['train']:.1f}\t{d['test']}\t{100 * d['test'] / N['test']:.1f}\t{c}\t| " + "; ".join(x for _, _, x in sorted(ex[c], reverse=True)[:4]))


if __name__ == "__main__":
    classify() if sys.argv[1] == "classify" else table()
