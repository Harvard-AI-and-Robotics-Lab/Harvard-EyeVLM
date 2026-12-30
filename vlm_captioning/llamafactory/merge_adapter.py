#!/usr/bin/env python3
"""Merge a LoRA adapter (with optional modules_to_save, e.g. the full multi_modal_projector) into its base
model and save a standalone checkpoint for vLLM, which cannot load vision LoRA or modules_to_save.

    python vlm_captioning/llamafactory/merge_adapter.py <adapter_dir> <out_dir>

The processor (tokenizer + chat template) is taken from the adapter dir, i.e. what training saved.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()

    base = json.loads((args.adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload(safe_merge=True)
    # Fully trained modules (modules_to_save) must end up in the merged model, not the base weights.
    merged = model.state_dict()
    with safe_open(str(args.adapter / "adapter_model.safetensors"), "pt") as f:
        for key in (k for k in f.keys() if "lora_" not in k):
            name = key.removeprefix("base_model.model.")
            assert torch.equal(merged[name].cpu(), f.get_tensor(key).to(merged[name].dtype)), f"{name} not merged"
            print(f"checked {name}")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    AutoProcessor.from_pretrained(args.adapter).save_pretrained(args.output)
    print(f"merged {args.adapter} onto {base} -> {args.output}")


if __name__ == "__main__":
    main()
