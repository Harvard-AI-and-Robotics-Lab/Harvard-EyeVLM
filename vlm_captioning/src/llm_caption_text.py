#!/usr/bin/env python3
"""Local open-source LLM caption generation for VLM fundus captioning.

Text-only causal-LM captioner. Generates one clinical target caption per
record from the structured fundus exam fields, using the region-note prompt by
default (`llm_prompting_notes.py`). No external API backends: only local
Hugging Face models run here (privacy requirement).

Supported caption LLMs (override via `--llm-model` / `LLM_MODEL`):
  - meta-llama/Llama-3.1-8B-Instruct   (default; clean re: subject models)
  - Qwen/Qwen3-8B                       (most recent)
Any other HF causal-LM id also works.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from common import raise_model_loading_help, require
from llm_prompting import (
    DEFAULT_LLM_PROMPT_MODE as BASE_LLM_PROMPT_MODE,
    LLM_PROMPT_MODES as BASE_LLM_PROMPT_MODES,
    LLM_PROMPT_VERSION as BASE_LLM_PROMPT_VERSION,
    SYSTEM_PROMPT as BASE_SYSTEM_PROMPT,
    build_llm_user_prompt as build_base_llm_user_prompt,
    clean_generated_caption,
    invalid_caption_reason as base_invalid_caption_reason,
    validate_llm_prompt_mode as validate_base_llm_prompt_mode,
)
from llm_prompting_notes import (
    REGION_NOTE_LLM_PROMPT_MODE,
    REGION_NOTE_LLM_PROMPT_VERSION,
    REGION_NOTE_SYSTEM_PROMPT,
    build_region_note_llm_user_prompt,
    region_note_feedback_message,
    region_note_invalid_caption_reason,
)

_CAPTION_LOAD_HINTS = [
    "If this happened with --load-in-4bit, try a non-4-bit load on a GPU node to isolate quantization.",
    "Confirm the model id is a text causal-LM, e.g. meta-llama/Llama-3.1-8B-Instruct or Qwen/Qwen3-8B.",
]


# Default caption generator. Both supported models are first-class aliases.
DEFAULT_LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_LLM_PROMPT_MODE = REGION_NOTE_LLM_PROMPT_MODE
LLM_PROMPT_MODES = BASE_LLM_PROMPT_MODES + (REGION_NOTE_LLM_PROMPT_MODE,)
LLM_MODEL_ALIASES = {
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-8b-instruct": "Qwen/Qwen3-8B",
    "qwen": "Qwen/Qwen3-8B",
}


def is_region_note_prompt_mode(prompt_mode: str) -> bool:
    return str(prompt_mode or "").strip().lower() == REGION_NOTE_LLM_PROMPT_MODE


def validate_llm_prompt_mode(prompt_mode: str) -> str:
    mode = str(prompt_mode or "").strip().lower()
    if mode == REGION_NOTE_LLM_PROMPT_MODE:
        return mode
    return validate_base_llm_prompt_mode(mode)


def llm_prompt_version(prompt_mode: str) -> str:
    if is_region_note_prompt_mode(prompt_mode):
        return REGION_NOTE_LLM_PROMPT_VERSION
    return BASE_LLM_PROMPT_VERSION


def _system_prompt(prompt_mode: str) -> str:
    if is_region_note_prompt_mode(prompt_mode):
        return REGION_NOTE_SYSTEM_PROMPT
    return BASE_SYSTEM_PROMPT


def _user_prompt(row: dict[str, str], rule_caption: str, prompt_mode: str) -> str:
    if is_region_note_prompt_mode(prompt_mode):
        return build_region_note_llm_user_prompt(row, rule_caption)
    return build_base_llm_user_prompt(row, rule_caption, prompt_mode)


def _invalid_caption_reason(caption: str, request: "LLMCaptionRequest", prompt_mode: str) -> str:
    if is_region_note_prompt_mode(prompt_mode):
        return region_note_invalid_caption_reason(caption, request.max_chars, request.row)
    return base_invalid_caption_reason(caption, request.max_chars)


@dataclass(frozen=True)
class LLMCaptionRequest:
    sample_id: str
    row: dict[str, str]
    rule_caption: str
    max_chars: int


@dataclass(frozen=True)
class LLMCaptionResult:
    caption: str
    fallback_reason: str = ""

    @property
    def used_llm(self) -> bool:
        return not self.fallback_reason


def fallback_caption_result(
    request: LLMCaptionRequest,
    fallback_reason: str,
    prompt_mode: str,
) -> LLMCaptionResult:
    """Return a validated rule-caption fallback, or an empty skip result.

    If the rule caption itself fails validation, return an empty caption with a
    `fallback_unsafe:` reason so the row is skipped rather than polluted.
    """
    fallback_issue = _invalid_caption_reason(request.rule_caption, request, prompt_mode)
    if fallback_issue:
        return LLMCaptionResult("", f"{fallback_reason};fallback_unsafe:{fallback_issue}")
    return LLMCaptionResult(request.rule_caption, fallback_reason)


def resolve_llm_model(model_name: str) -> str:
    key = str(model_name or "").strip()
    if not key:
        return DEFAULT_LLM_MODEL
    return LLM_MODEL_ALIASES.get(key.lower(), key)


def _is_qwen3(model_name: str) -> bool:
    return "qwen3" in model_name.lower()


def _is_oom_error(torch_mod: Any, exc: Exception) -> bool:
    """True if `exc` is a CUDA out-of-memory error (mirrors generate_captions.py)."""
    oom_type = getattr(torch_mod, "OutOfMemoryError", ())
    return isinstance(exc, oom_type) or "out of memory" in str(exc).lower()


class LocalHFLLMCaptioner:
    """Local Hugging Face text causal-LM caption generator (batched)."""

    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        device_map: str = "auto",
        load_in_4bit: bool = False,
        max_new_tokens: int = 256,
        prompt_mode: str = DEFAULT_LLM_PROMPT_MODE,
        dtype: str = "auto",
        do_sample: bool | None = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_retries: int = 0,
        feedback: bool = False,
        rule_fallback: bool = True,
    ) -> None:
        self.model_name = resolve_llm_model(model_name)
        self.prompt_mode = validate_llm_prompt_mode(prompt_mode)
        self.max_new_tokens = max_new_tokens
        # region-note mode generates with sampling by default (per-record diversity);
        # callers can force greedy with do_sample=False for full determinism.
        self.do_sample = is_region_note_prompt_mode(self.prompt_mode) if do_sample is None else bool(do_sample)
        self.temperature = temperature
        self.top_p = top_p
        # Re-sample a failing draft up to this many extra times before falling
        # back to the rule caption (only meaningful with sampling on). 0 = the
        # original single-pass behavior. Validators are unchanged, so retries
        # cannot reduce faithfulness — they only give a dropped finding another
        # chance to appear in a clean LLM caption.
        self.max_retries = max(0, int(max_retries))
        # Odd retry rounds show the model its rejected draft plus the validator's reason (quoting the
        # note text) and ask for a correction; even rounds re-sample from scratch. region-note mode only.
        self.feedback = bool(feedback) and is_region_note_prompt_mode(self.prompt_mode)
        # False: a row that never passes is skipped (empty caption) instead of getting the rule caption.
        self.rule_fallback = bool(rule_fallback)
        # Qwen3 emits <think>...</think> reasoning by default; disable it so the
        # whole token budget goes to the caption (the reasoning is also stripped
        # downstream by clean_generated_caption, but disabling avoids truncation).
        self.disable_thinking = _is_qwen3(self.model_name)
        self.generated_count = 0
        self.torch = require("torch")
        transformers = require("transformers")

        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if device_map:
            model_kwargs["device_map"] = device_map
        dtype_map = {
            "bfloat16": self.torch.bfloat16,
            "float16": self.torch.float16,
            "float32": self.torch.float32,
        }
        dtype_key = str(dtype or "auto").strip().lower()
        if dtype_key != "auto" and dtype_key not in dtype_map:
            raise ValueError("--llm-dtype must be one of: auto, bfloat16, float16, float32")
        if dtype_key != "auto":
            model_kwargs["torch_dtype"] = dtype_map[dtype_key]
        elif self.torch.cuda.is_available():
            model_kwargs["torch_dtype"] = self.torch.bfloat16
        if load_in_4bit:
            if not hasattr(transformers, "BitsAndBytesConfig"):
                raise SystemExit(
                    "This Transformers version does not expose BitsAndBytesConfig; "
                    "upgrade transformers or run without --llm-load-in-4bit."
                )
            compute_dtype = (
                self.torch.bfloat16 if self.torch.cuda.is_available() else self.torch.float32
            )
            model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        try:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs,
            )
        except RuntimeError as exc:
            raise_model_loading_help(exc, self.model_name, extra_hints=_CAPTION_LOAD_HINTS)

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model.eval()

    def _messages(self, request: LLMCaptionRequest) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": _system_prompt(self.prompt_mode)},
            {"role": "user", "content": _user_prompt(request.row, request.rule_caption, self.prompt_mode)},
        ]

    def _feedback_prompt_text(self, request: LLMCaptionRequest, draft: str, reason: str) -> str:
        messages = self._messages(request) + [
            {"role": "assistant", "content": draft},
            {"role": "user", "content": region_note_feedback_message(reason, request.row)},
        ]
        return self._render(messages)

    def _prompt_text(self, request: LLMCaptionRequest) -> str:
        return self._render(self._messages(request))

    def _render(self, messages: list[dict[str, str]]) -> str:
        if self.disable_thinking:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
            except TypeError:
                pass
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def _draft_captions(self, requests: list[LLMCaptionRequest], prompt_texts: list[str] | None = None) -> list[str]:
        """Generate + clean one caption draft per request (no validation).

        This is the raw model pass shared by every retry round: tokenize the
        batch, run a single `model.generate`, then decode and clean each output.
        Sampling state advances across calls, so re-drafting the same request
        yields a different caption (no per-item seed needed). `prompt_texts`
        overrides the default prompts (used by feedback rounds).
        """
        if prompt_texts is None:
            prompt_texts = [self._prompt_text(request) for request in requests]
        inputs = self.tokenizer(prompt_texts, padding=True, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {key: value.to(device) for key, value in inputs.items()}

        generate_kwargs: dict[str, Any] = {
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            generate_kwargs["temperature"] = self.temperature
            generate_kwargs["top_p"] = self.top_p

        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                **generate_kwargs,
            )

        prompt_width = int(inputs["input_ids"].shape[-1])
        captions: list[str] = []
        for output_ids in outputs:
            generated_ids = output_ids[prompt_width:]
            raw = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            captions.append(clean_generated_caption(raw))
            self.generated_count += 1
        return captions

    def rewrite_batch(self, requests: list[LLMCaptionRequest]) -> list[LLMCaptionResult]:
        if not requests:
            return []

        results: list[LLMCaptionResult | None] = [None] * len(requests)
        last_reason: dict[int, str] = {}
        last_draft: dict[int, str] = {}
        pending = list(range(len(requests)))
        rounds = 1 + self.max_retries  # round 0 is the original single pass
        for r in range(rounds):
            if not pending:
                break
            sub = [requests[i] for i in pending]
            prompts = None
            if self.feedback and r % 2 == 1:
                prompts = [self._feedback_prompt_text(requests[i], last_draft[i], last_reason[i]) for i in pending]
            try:
                caps = self._draft_captions(sub, prompts)
            except Exception as exc:
                # First pass: let the outer OOM-halver (generate_captions.py
                # `_rewrite_with_oom_retry`) split the batch. Retry passes: a
                # still-failing generate just stops the retries and the remaining
                # rows fall back below — never crash the shard on a retry.
                if r == 0 or not _is_oom_error(self.torch, exc):
                    raise
                break
            next_pending: list[int] = []
            for idx, caption in zip(pending, caps):
                reason = _invalid_caption_reason(caption, requests[idx], self.prompt_mode)
                if reason:
                    last_reason[idx] = reason
                    last_draft[idx] = caption
                    next_pending.append(idx)
                else:
                    results[idx] = LLMCaptionResult(caption)
            pending = next_pending

        # Anything still failing after all retries -> rule caption (or skip).
        for idx in pending:
            if self.rule_fallback:
                results[idx] = fallback_caption_result(requests[idx], last_reason[idx], self.prompt_mode)
            else:
                results[idx] = LLMCaptionResult("", f"{last_reason[idx]};no_rule_fallback")
        return results  # type: ignore[return-value]
