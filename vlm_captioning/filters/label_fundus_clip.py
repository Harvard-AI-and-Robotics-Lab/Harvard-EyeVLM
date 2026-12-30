#!/usr/bin/env python3
"""Score every image as fundus vs external-eye via zero-shot CLIP.

Port of the inference path from
fundus_generation/notebooks/fundus_external_eye_audit.ipynb (cells s2 and s3).

Model + prompts follow the earlier audit notebook; the threshold
default (0.90) is the value calibrated there. Per-image output:

  image_path, p_fundus, p_external, is_fundus

is_fundus = (p_fundus >= --threshold).

Resume-safe: rows already in the output CSV are skipped on subsequent runs.
Append mode preserves prior progress, so the run can be interrupted and
restarted without loss.

This runs on the full all.csv (the audit used
the colour subset only). The prompt set was tuned on color images, so B&W
fundus scores may be noisier near the threshold. We persist p_fundus so the
threshold can be retuned downstream without re-running CLIP.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caption_utils import KEY_COL  # noqa: E402
from common import require  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


DEFAULT_ALL_CSV = Path(
    "/path/to/data_root/Clip_Fundus/"
    "Clip_Fundus_224_Final/annotations/all.csv"
)
DEFAULT_IMG_ROOT = Path(
    "/path/to/Clip_Fundus_224_Final"
)
DEFAULT_STRIP = "Clip_Fundus/"
DEFAULT_OUTPUT = SCRIPT_DIR / "cache" / "fundus_clip_scores.csv"
DEFAULT_MODEL = "openai/clip-vit-large-patch14"
DEFAULT_THRESHOLD = 0.90
DEFAULT_BATCH_SIZE = 256

# Verbatim from cell s2 of fundus_external_eye_audit.ipynb.
FUNDUS_PROMPTS = (
    "a fundus photograph of the retina showing the optic disc and blood vessels",
    "a colour fundus image showing the macula and optic nerve head",
    "a retinal fundus photograph with visible blood vessels on an orange background",
)
EXTERNAL_PROMPTS = (
    "an external photograph of a human eye showing the iris and sclera",
    "a close-up photo of an eye with visible iris, pupil and white sclera",
    "a photograph of an eye taken with a regular camera showing eyelids and iris",
)


def _to_abs(rel: str, image_root: Path, strip_prefix: str) -> Path:
    if rel.startswith(strip_prefix):
        return image_root / rel[len(strip_prefix):]
    return image_root / rel


def _load_image_paths(input_csv: Path, max_images: int | None) -> list[str]:
    paths: list[str] = []
    with input_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if KEY_COL not in (reader.fieldnames or []):
            raise SystemExit(f"Column '{KEY_COL}' not in {input_csv}")
        for row in reader:
            rel = (row.get(KEY_COL) or "").strip()
            if not rel:
                continue
            paths.append(rel)
            if max_images is not None and len(paths) >= max_images:
                break
    return paths


def _load_done_set(output_csv: Path) -> set[str]:
    if not output_csv.exists():
        return set()
    done: set[str] = set()
    with output_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ipp = (row.get(KEY_COL) or "").strip()
            if ipp:
                done.add(ipp)
    return done


def _unwrap_features(out):
    """transformers >=5 returns BaseModelOutputWithPooling from get_*_features
    instead of a raw tensor; older versions return the tensor directly."""
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    return out


def _build_text_features(model, processor, device, torch, F):
    """Average per-class embeddings, normalize twice."""
    with torch.no_grad():
        fundus_inputs = processor(text=list(FUNDUS_PROMPTS), return_tensors="pt", padding=True).to(device)
        fundus_feats = _unwrap_features(model.get_text_features(**fundus_inputs))
        fundus_feats = F.normalize(fundus_feats, dim=-1).mean(dim=0, keepdim=True)
        fundus_feats = F.normalize(fundus_feats, dim=-1)

        ext_inputs = processor(text=list(EXTERNAL_PROMPTS), return_tensors="pt", padding=True).to(device)
        ext_feats = _unwrap_features(model.get_text_features(**ext_inputs))
        ext_feats = F.normalize(ext_feats, dim=-1).mean(dim=0, keepdim=True)
        ext_feats = F.normalize(ext_feats, dim=-1)

    # Stack: [fundus, external] -> softmax over these two gives P(fundus), P(external).
    return torch.cat([fundus_feats, ext_feats], dim=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-csv", type=Path, default=DEFAULT_ALL_CSV,
                   help="Any CSV with an 'image_path' column. Accepts all.csv directly.")
    p.add_argument("--image-root", type=Path, default=DEFAULT_IMG_ROOT)
    p.add_argument("--strip-prefix", default=DEFAULT_STRIP)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="HuggingFace CLIP checkpoint name.")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="is_fundus = (p_fundus >= this). Default 0.90 from the audit calibration.")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--max-images", type=int, default=None,
                   help="Cap input image count (smoke).")
    p.add_argument("--device", default="auto",
                   help="auto/cuda/cpu/cuda:0 etc.")
    p.add_argument("--flush-every", type=int, default=20,
                   help="Flush CSV every N batches (resume granularity).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_csv = args.input_csv.resolve()
    image_root = args.image_root.resolve()
    out_csv = args.output.resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.is_file():
        raise FileNotFoundError(input_csv)
    if not image_root.is_dir():
        raise FileNotFoundError(image_root)

    torch = require("torch")
    F = torch.nn.functional
    transformers = require("transformers")
    CLIPModel = transformers.CLIPModel
    CLIPProcessor = transformers.CLIPProcessor

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[label-fundus] input  : {input_csv}")
    print(f"[label-fundus] output : {out_csv}")
    print(f"[label-fundus] model  : {args.model}")
    print(f"[label-fundus] device : {device}")
    print(f"[label-fundus] batch  : {args.batch_size}")
    print(f"[label-fundus] thresh : {args.threshold}")

    all_paths = _load_image_paths(input_csv, args.max_images)
    print(f"[label-fundus] total input images: {len(all_paths):,}")

    done = _load_done_set(out_csv)
    if done:
        print(f"[label-fundus] resume: {len(done):,} already scored, skipping those")
    to_do = [p for p in all_paths if p not in done]
    print(f"[label-fundus] to score: {len(to_do):,}")
    if not to_do:
        print("[label-fundus] nothing to do; exiting")
        return

    print(f"[label-fundus] loading CLIP processor + model...")
    processor = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device)
    model.eval()
    text_feats = _build_text_features(model, processor, device, torch, F)
    print(f"[label-fundus] text embeddings ready (shape={tuple(text_feats.shape)})")

    write_mode = "a" if done else "w"
    n_ok = 0
    n_skipped = 0
    batch_iter = range(0, len(to_do), args.batch_size)
    if tqdm is not None:
        batch_iter = tqdm(batch_iter, unit="batch", total=(len(to_do) + args.batch_size - 1) // args.batch_size)

    with out_csv.open(write_mode, encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        if not done:
            writer.writerow(["image_path", "p_fundus", "p_external", "is_fundus"])

        flushed_batches = 0
        for start in batch_iter:
            batch_paths = to_do[start: start + args.batch_size]
            images: list[Image.Image] = []
            valid_paths: list[str] = []
            for rel in batch_paths:
                try:
                    img = Image.open(_to_abs(rel, image_root, args.strip_prefix)).convert("RGB")
                    images.append(img)
                    valid_paths.append(rel)
                except Exception:
                    n_skipped += 1

            if not images:
                continue

            inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                img_feats = _unwrap_features(model.get_image_features(**inputs))
                img_feats = F.normalize(img_feats, dim=-1)
                logits = (img_feats @ text_feats.T) * model.logit_scale.exp()
                probs = logits.softmax(dim=-1).cpu().numpy()

            for rel, (p_fundus, p_ext) in zip(valid_paths, probs, strict=True):
                p_fundus = float(p_fundus)
                p_ext = float(p_ext)
                is_fundus = p_fundus >= args.threshold
                writer.writerow([rel, f"{p_fundus:.4f}", f"{p_ext:.4f}", "true" if is_fundus else "false"])
                n_ok += 1

            flushed_batches += 1
            if flushed_batches % args.flush_every == 0:
                fout.flush()

        fout.flush()

    print(
        f"[label-fundus] done. scored={n_ok:,} unreadable_skipped={n_skipped:,} "
        f"output={out_csv}"
    )


if __name__ == "__main__":
    main()
