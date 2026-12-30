#!/usr/bin/env python3
"""Pick in-context examples for few-shot prompting: for each test record, the k most similar training images
(DINOv2 CLS embedding, cosine) and k random training images, from the colour training pool.

    python vlm_captioning/llamafactory/fewshot_neighbors.py --ids <test_exam5000.txt> --out <data disk>/fewshot

Writes <out>/neighbors.json: {test_id: {"retrieved": [train_id, ...], "random": [train_id, ...]}} (k = 5),
plus the embeddings (<out>/emb_{train,test}.npy, float16, L2-normalised) so the search can be rerun.
Training and test patients are disjoint by construction (patient-level split). Prints counts only.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

DATA_DIR = Path("/path/to/fundus_vlm/data/lf_70_15_15")
IMAGE_ROOT = Path("/path/to/Clip_Fundus_224_Final/images")


class Images(Dataset):
    def __init__(self, paths: list[str], processor):
        self.paths, self.processor = paths, processor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(IMAGE_ROOT / self.paths[i]).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]


@torch.no_grad()
def embed(paths: list[str], model, processor, batch: int, workers: int) -> np.ndarray:
    out = []
    for n, x in enumerate(DataLoader(Images(paths, processor), batch_size=batch, num_workers=workers)):
        e = model(pixel_values=x.to("cuda", torch.float16)).pooler_output
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).half().cpu())
        if n % 200 == 0:
            print(f"  {min((n + 1) * batch, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", default="no_metadata_colour", help="training cell used as the example pool")
    ap.add_argument("--encoder", default="facebook/dinov2-base")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ids = {line.split("\t")[0].strip() for line in args.ids.open() if line.strip()}
    test = [r for r in map(json.loads, (DATA_DIR / "no_metadata" / "test.jsonl").open()) if r["id"] in ids]
    train = [json.loads(line) for line in (DATA_DIR / args.pool / "train.jsonl").open()]
    train_ids = [r.get("id") or r["images"][0] for r in train]
    print(f"{len(test)} test records, {len(train)} pool records", flush=True)

    processor = AutoImageProcessor.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder, torch_dtype=torch.float16).to("cuda").eval()
    for name, recs in (("test", test), ("train", train)):
        f = args.out / f"emb_{name}.npy"
        if not f.exists():
            np.save(f, embed([r["images"][0] for r in recs], model, processor, args.batch, args.workers))
    et = torch.from_numpy(np.load(args.out / "emb_test.npy")).cuda()
    ep = torch.from_numpy(np.load(args.out / "emb_train.npy")).cuda()

    rng = random.Random(args.seed)
    neighbors = {}
    for s in range(0, len(test), 256):
        top = (et[s:s + 256] @ ep.T).topk(args.k, dim=-1).indices.cpu().tolist()
        for r, idx in zip(test[s:s + 256], top):
            neighbors[r["id"]] = {"retrieved": [train_ids[i] for i in idx],
                                  "random": [train_ids[i] for i in rng.sample(range(len(train)), args.k)]}
    (args.out / "neighbors.json").write_text(json.dumps(neighbors))
    print(f"wrote neighbors for {len(neighbors)} test records (k={args.k}) to {args.out}")


if __name__ == "__main__":
    main()
