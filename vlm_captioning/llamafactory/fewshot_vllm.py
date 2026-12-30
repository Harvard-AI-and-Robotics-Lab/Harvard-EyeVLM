#!/usr/bin/env python3
"""Few-shot prompting baselines with vLLM, and the nearest-neighbour report retrieval baseline.

In-context examples come from fewshot_neighbors.py (k most similar or k random colour training images).
Each example is one user turn (its image + the instruction) followed by an assistant turn (its training
report); the test image comes last. Same instruction, decoding and output format as predict_vllm.py.

    python vlm_captioning/llamafactory/fewshot_vllm.py --model Qwen/Qwen3-VL-8B-Instruct --k 5 --select retrieved \
        --neighbors <fewshot>/neighbors.json --ids <test_exam5000.txt> --output <pred>/fewshot/qwen3vl_8b_k5_retrieved.jsonl
    python vlm_captioning/llamafactory/fewshot_vllm.py --retrieval-baseline --neighbors ... --ids ... --output ...

Resume-safe (ids already in --output are skipped). Prints counts only.
"""

import argparse
import json
from pathlib import Path

DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")
IMAGE_ROOT = Path("/path/to/Clip_Fundus_224_Final/images")
CHUNK = 1000


def text(r: dict, role: str) -> str:
    return next(m["content"] for m in r["messages"] if m["role"] == role).replace("<image>", "").strip()


def turn(r: dict) -> dict:
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": (IMAGE_ROOT / r["images"][0]).as_uri()}},
                                        {"type": "text", "text": text(r, "user")}]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--select", choices=["retrieved", "random"], default="retrieved")
    ap.add_argument("--retrieval-baseline", action="store_true", help="predict the report of the nearest training image")
    ap.add_argument("--neighbors", type=Path, required=True)
    ap.add_argument("--pool", default="no_metadata_colour")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    neighbors = json.loads(args.neighbors.read_text())
    ids = {line.split("\t")[0].strip() for line in args.ids.open() if line.strip()}
    test = [r for r in map(json.loads, (DATA_DIR / "no_metadata" / "test.jsonl").open()) if r["id"] in ids]
    sel = "retrieved" if args.retrieval_baseline else args.select
    k = 1 if args.retrieval_baseline else args.k
    need = {t for r in test for t in neighbors[r["id"]][sel][:k]}
    pool = {}
    for line in (DATA_DIR / args.pool / "train.jsonl").open():
        r = json.loads(line)
        if r["id"] in need:
            pool[r["id"]] = r

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in args.output.open()} if args.output.exists() else set()
    todo = [r for r in test if r["id"] not in done]
    print(f"{len(test)} test records, {len(done)} done, {len(todo)} to go; k={k}, select={sel}", flush=True)
    if not todo:
        return

    def record(r: dict, prediction: str, **extra) -> str:
        return json.dumps({"id": r["id"], "image": r["images"][0], "prediction": prediction,
                           "reference": text(r, "assistant"), "k": k, "select": sel, **extra}) + "\n"

    if args.retrieval_baseline:
        with args.output.open("a") as out:
            for r in todo:
                out.write(record(r, text(pool[neighbors[r["id"]]["retrieved"][0]], "assistant")))
        print(f"wrote {len(todo)} retrieval-baseline predictions")
        return

    from vllm import LLM, SamplingParams  # noqa: PLC0415

    llm = LLM(model=args.model, max_model_len=args.max_model_len, limit_mm_per_prompt={"image": k + 1},
              allowed_local_media_path=str(IMAGE_ROOT), gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    def chat(r: dict) -> list[dict]:
        msgs = []
        for t in neighbors[r["id"]][sel][:k]:
            ex = pool[t]
            msgs += [turn(ex), {"role": "assistant", "content": text(ex, "assistant")}]
        return msgs + [turn(r)]

    with args.output.open("a") as out:
        for s in range(0, len(todo), CHUNK):
            chunk = todo[s:s + CHUNK]
            for r, res in zip(chunk, llm.chat([chat(r) for r in chunk], params, use_tqdm=True)):
                g = res.outputs[0]
                out.write(record(r, g.text.strip(), finish_reason=g.finish_reason, n_tokens=len(g.token_ids)))
            out.flush()
            print(f"{s + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
