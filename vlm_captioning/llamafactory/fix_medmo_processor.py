#!/usr/bin/env python3
"""Make a merged MedMO checkpoint usable with vLLM / transformers 5.x.

With transformers 5.x, MedMO's own processor leaves `<|image_pad|>` unexpanded (1 image token instead of
one per image patch), so the model never sees the image at inference. Training is unaffected because
LLaMA-Factory expands image tokens itself. MedMO is built on Qwen3-VL with an identical vocabulary, so we
copy Qwen3-VL-4B-Instruct's processor and tokenizer files into the merged dir, keeping MedMO's pixel range.

    python fix_medmo_processor.py <merged_medmo_dir> [--qwen Qwen/Qwen3-VL-4B-Instruct]

Check afterwards: the number of distinct predictions on test should be in the thousands, not ~100.
"""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
         "vocab.json", "merges.txt", "chat_template.json")
MEDMO_PIXELS = {"min_pixels": 1024, "max_pixels": 1638400}  # from MedMO's own preprocessor_config.json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged_dir", type=Path)
    ap.add_argument("--qwen", default="Qwen/Qwen3-VL-4B-Instruct")
    args = ap.parse_args()

    src = Path(snapshot_download(args.qwen, allow_patterns=list(FILES)))
    for name in FILES:
        if (src / name).exists():
            shutil.copy(src / name, args.merged_dir / name)
    for name in ("preprocessor_config.json",):  # images only; the video config is left as Qwen ships it
        p = args.merged_dir / name
        if p.exists():
            cfg = json.loads(p.read_text())
            cfg.update(MEDMO_PIXELS)
            cfg["size"] = {"shortest_edge": MEDMO_PIXELS["min_pixels"], "longest_edge": MEDMO_PIXELS["max_pixels"]}
            p.write_text(json.dumps(cfg, indent=2))
    print(f"replaced processor/tokenizer files in {args.merged_dir} with {args.qwen}'s (MedMO pixel range kept)")


if __name__ == "__main__":
    main()
