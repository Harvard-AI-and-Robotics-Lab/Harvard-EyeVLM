#!/usr/bin/env python3
"""Stage A: generate one LLM target caption per kept fundus image.

Runs a local open-source text LLM (Llama-3.1-8B-Instruct or Qwen3-8B by
default) over the fundus-filtered subset (`keep_fundus.csv`) and writes a
per-image caption table. Every kept image is captioned individually — there
is NO deduplication by note content. The resulting captions are reused, as-is,
across every format x metadata cell by `build_captioning_dataset.py`, so the
LLM is run exactly once for the whole dataset.

This script is one data-parallel SHARD worker: it processes the captionable
rows whose position in the stream satisfies `index %% num_shards == shard`,
pinned to a single GPU via CUDA_VISIBLE_DEVICES by the parallel dispatcher.
Resume-safe: image_paths already present in the output are skipped.

Output JSONL (one object per image):
    {"image_path": str, "caption": str, "fallback_reason": str, "used_llm": bool}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caption_text import build_caption  # noqa: E402
from caption_utils import KEY_COL, _clean, load_keep_paths  # noqa: E402
from common import require  # noqa: E402
from llm_caption_text import (  # noqa: E402
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROMPT_MODE,
    LLM_PROMPT_MODES,
    LLMCaptionRequest,
    LocalHFLLMCaptioner,
    is_region_note_prompt_mode,
    llm_prompt_version,
    resolve_llm_model,
    validate_llm_prompt_mode,
)
from llm_prompting import has_target_caption_input  # noqa: E402
from llm_prompting_notes import documented_region_note_fields  # noqa: E402


def row_is_captionable(row: dict[str, str], prompt_mode: str) -> bool:
    """A row can be captioned only if the prompt it will use has note fields.

    Base prompt needs `has_target_caption_input`; the region-note prompt additionally
    needs non-empty `documented_region_note_fields` (its `_polish_value` strips noise
    like DFE/OD/dates, which can empty a field that passed the base gate). Gating
    here prevents `build_region_note_llm_user_prompt` from ever raising mid-batch.
    """
    if not has_target_caption_input(row):
        return False
    if is_region_note_prompt_mode(prompt_mode):
        return bool(documented_region_note_fields(row))
    return True

DEFAULT_ALL_PATH = Path(
    "/path/to/data_root/Clip_Fundus/"
    "Clip_Fundus_224_Final/annotations/all.csv"
)


def parse_bool_or_auto(raw: str, default: bool | None) -> bool | None:
    v = str(raw or "").strip().lower()
    if v in {"", "auto"}:
        return default
    if v in {"1", "true", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"expected boolean or 'auto', got {raw!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all-path", type=Path, default=DEFAULT_ALL_PATH)
    p.add_argument("--keep-paths", type=Path, required=True,
                   help="keep_fundus.csv (the fundus-filter keep list).")
    p.add_argument("--output", type=Path, required=True,
                   help="Shard output JSONL, e.g. captions_shard_0.jsonl.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    p.add_argument("--prompt-mode", choices=LLM_PROMPT_MODES, default=DEFAULT_LLM_PROMPT_MODE)
    p.add_argument("--device-map", default="auto")
    p.add_argument("--llm-load-in-4bit", action="store_true")
    p.add_argument("--llm-dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-chars", type=int, default=512)
    p.add_argument("--do-sample", default="auto", help="auto/true/false (auto=on for region_note).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--llm-retries", type=int, default=0,
                   help="Re-sample a failing draft up to N extra times before falling back "
                        "to the rule caption (0 = original single-pass behavior).")
    p.add_argument("--llm-feedback", action="store_true",
                   help="region-note mode: odd retry rounds show the model its rejected draft and the "
                        "validator's reason (quoting the note) and ask for a correction.")
    p.add_argument("--no-rule-fallback", action="store_true",
                   help="Skip (empty caption) rows that never pass validation instead of writing "
                        "the rule-template caption.")
    p.add_argument("--redo-nonclean", action="store_true",
                   help="Reprocess only the non-clean rows (rule-fallback + skip) already in the "
                        "output dir, keeping clean LLM captions; appends new records (merge picks "
                        "the latest). Pair with --llm-retries to raise the clean rate.")
    p.add_argument("--max-images", type=int, default=None, help="Cap captionable images (smoke).")
    p.add_argument("--report-every", type=int, default=2000)
    return p.parse_args()


def iter_shard_rows(all_path: Path, keep: set[str], shard: int, num_shards: int,
                    max_images: int | None, prompt_mode: str):
    """Yield (image_path, row) for captionable kept rows in this shard.

    The captionable stream = kept rows whose chosen prompt has note fields
    (see `row_is_captionable`), in all.csv order. Shard membership is by position
    in that stream so every worker gets a disjoint, balanced slice deterministically.
    """
    cidx = 0
    with all_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ip = _clean(row.get(KEY_COL, ""))
            if not ip or ip not in keep:
                continue
            if not row_is_captionable(row, prompt_mode):
                continue
            if max_images is not None and cidx >= max_images:
                break
            if cidx % num_shards == shard:
                yield ip, row
            cidx += 1


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0 or not (0 <= args.shard < args.num_shards):
        raise SystemExit(f"bad shard/num_shards: {args.shard}/{args.num_shards}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    keep = load_keep_paths(args.keep_paths)
    resolved_model = resolve_llm_model(args.llm_model)
    prompt_mode = validate_llm_prompt_mode(args.prompt_mode)
    do_sample = parse_bool_or_auto(args.do_sample, default=None)

    # Resume: skip image_paths already recorded by ANY shard in this output dir
    # (global done-set). Robust to changing the shard count between runs, and
    # includes both captioned and recorded-skip rows so nothing is reprocessed.
    #
    # --redo-nonclean: reprocess only the NON-clean rows (rule-fallback + skip)
    # so they get another chance with retries on, while leaving clean LLM
    # captions untouched. Classify by the LATEST record per image_path (mirrors
    # the merge's last-wins dedup) and mark done only those whose latest record
    # is a clean LLM caption. New records append; merge keeps the newest.
    done: set[str] = set()
    if args.redo_nonclean:
        latest: dict[str, dict] = {}
        for shard_file in sorted(args.output.parent.glob("captions_shard_*.jsonl")):
            with shard_file.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ip = rec.get("image_path")
                    if ip is not None:
                        latest[ip] = rec  # last wins
        done = {
            ip for ip, rec in latest.items()
            if rec.get("caption", "").strip() and not rec.get("fallback_reason")
        }
    else:
        for shard_file in sorted(args.output.parent.glob("captions_shard_*.jsonl")):
            with shard_file.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(json.loads(line)["image_path"])
                    except (json.JSONDecodeError, KeyError):
                        continue

    print(
        f"[gen-captions] shard {args.shard}/{args.num_shards}  model={resolved_model}  "
        f"prompt={prompt_mode}  4bit={args.llm_load_in_4bit}  batch={args.batch_size}  "
        f"retries={args.llm_retries}  feedback={args.llm_feedback}  "
        f"rule_fallback={not args.no_rule_fallback}  redo_nonclean={args.redo_nonclean}  "
        f"resume_done={len(done):,}",
        flush=True,
    )

    transformers = require("transformers")
    if hasattr(transformers, "set_seed"):
        transformers.set_seed(args.seed + args.shard)

    captioner = LocalHFLLMCaptioner(
        model_name=resolved_model,
        device_map=args.device_map,
        load_in_4bit=args.llm_load_in_4bit,
        max_new_tokens=args.max_new_tokens,
        prompt_mode=prompt_mode,
        dtype=args.llm_dtype,
        do_sample=do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        max_retries=args.llm_retries,
        feedback=args.llm_feedback,
        rule_fallback=not args.no_rule_fallback,
    )
    prompt_ver = llm_prompt_version(prompt_mode)

    n_written = 0
    n_fallback = 0
    n_skipped_unsafe = 0
    pending: list[LLMCaptionRequest] = []

    progress = None
    if tqdm is not None:
        progress = tqdm(desc=f"shard{args.shard}", unit="img")

    torch = require("torch")
    from llm_caption_text import LLMCaptionResult  # noqa: E402
    _OOM = getattr(torch, "OutOfMemoryError", RuntimeError)

    def _is_oom(exc: Exception) -> bool:
        return isinstance(exc, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in str(exc).lower()

    def _rewrite_with_oom_retry(batch: list[LLMCaptionRequest]) -> list:
        """Generate, halving the batch on CUDA OOM so one heavy batch can't kill
        the shard. Single items that still OOM are recorded as skips."""
        try:
            return captioner.rewrite_batch(batch)
        except (_OOM, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(batch) == 1:
                print(f"[gen-captions] shard {args.shard}: OOM on a single item, skipping it", flush=True)
                return [LLMCaptionResult("", "oom_single_item")]
            mid = len(batch) // 2
            print(f"[gen-captions] shard {args.shard}: OOM on batch of {len(batch)}, splitting", flush=True)
            return _rewrite_with_oom_retry(batch[:mid]) + _rewrite_with_oom_retry(batch[mid:])

    def flush(out_f) -> None:
        nonlocal n_written, n_fallback, n_skipped_unsafe
        if not pending:
            return
        results = _rewrite_with_oom_retry(pending)
        for req, res in zip(pending, results, strict=True):
            if not res.caption:
                # LLM and rule fallback both failed validation -> record an empty
                # skip row so resume does not re-attempt it (Stage B/merge drop empties).
                n_skipped_unsafe += 1
                out_f.write(json.dumps({
                    "image_path": req.sample_id,
                    "caption": "",
                    "fallback_reason": res.fallback_reason or "skipped",
                    "used_llm": False,
                }, ensure_ascii=False) + "\n")
            else:
                if res.fallback_reason:
                    n_fallback += 1
                out_f.write(json.dumps({
                    "image_path": req.sample_id,
                    "caption": res.caption,
                    "fallback_reason": res.fallback_reason,
                    "used_llm": res.used_llm,
                }, ensure_ascii=False) + "\n")
                n_written += 1
            if progress is not None:
                progress.update(1)
        out_f.flush()
        pending.clear()

    with args.output.open("a", encoding="utf-8") as out_f:
        for ip, row in iter_shard_rows(args.all_path, keep, args.shard, args.num_shards, args.max_images, prompt_mode):
            if ip in done:
                continue
            rule_caption, _ = build_caption(row, max_chars=args.max_chars, metadata="neither", opener_style="fixed")
            pending.append(LLMCaptionRequest(sample_id=ip, row=row, rule_caption=rule_caption, max_chars=args.max_chars))
            if len(pending) >= args.batch_size:
                flush(out_f)
                if args.report_every and n_written and n_written % args.report_every < args.batch_size:
                    print(f"[gen-captions] shard {args.shard}: written={n_written:,} fallback={n_fallback:,} "
                          f"skipped_unsafe={n_skipped_unsafe:,} llm_gen={captioner.generated_count:,}", flush=True)
        flush(out_f)

    if progress is not None:
        progress.close()
    print(
        f"[gen-captions] shard {args.shard} DONE: written={n_written:,} fallback={n_fallback:,} "
        f"skipped_unsafe={n_skipped_unsafe:,} llm_generations={captioner.generated_count:,} "
        f"prompt_version={prompt_ver} -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
