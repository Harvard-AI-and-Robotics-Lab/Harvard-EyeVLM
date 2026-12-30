#!/usr/bin/env python3
"""Local-LLM faithfulness judge for generated fundus captions.

Grades a VLM-generated caption against the SOURCE clinical note (no public APIs —
a local HF causal-LM, default Qwen3-8B; not the caption author, not an evaluated
VLM). Batched, left-padded, OOM-halving — same machinery shape as
`LocalHFLLMCaptioner` in llm_caption_text.py. Returns a per-record JSON verdict
{supported, contradicted, unsupported, faithfulness 0-1}.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from common import require

# Default judge = a family-DISJOINT local panel (none from the evaluated families
# Qwen / Gemma / Mistral) → no self-preference bias (PoLL, Verga 2024). Three recognized,
# vendor-diverse judges: Phi-4 (Microsoft, 14B), OLMo-2-32B-Instruct (AllenAI, 32B), Yi-1.5-34B-Chat
# (01.AI, 34B) — three orgs, none from the evaluated families (Qwen/Gemma/Mistral). All local, no APIs.
# NB Llama-3.1-8B was dropped as a judge (also the reference-caption distiller). Command-R-08-2024 (32B)
# was REPLACED by OLMo-2-32B after a 200-sample validation: Command-R missed ~62% of contradictions
# (recall 38%, faith-corr 0.77 vs an independent reference); OLMo-2 lifts contradiction recall to 77%
# and is the best-calibrated single judge (corr 0.88), raising panel-mean corr 0.88->0.90 and Fleiss
# kappa 0.50->0.60. (gpt-oss-20b was rejected — its transformers-5.9 path needs torch>=2.6
# 'torch.accelerator'; we pin torch 2.5.1. DeepSeek ruled out — trust_remote_code vs transformers 5.9.)
DEFAULT_JUDGE_PANEL = (
    "microsoft/phi-4",
    "allenai/OLMo-2-0325-32B-Instruct",
    "01-ai/Yi-1.5-34B-Chat",
)
DEFAULT_JUDGE_MODEL = DEFAULT_JUDGE_PANEL[0]

JUDGE_SYSTEM_PROMPT = (
    "You are an ophthalmology expert grading whether a generated fundus caption is faithful "
    "to a source exam note. Judge ONLY against the note (the note is ground truth).\n"
    "For each clinical claim in the caption decide:\n"
    "- supported: the claim is stated in or directly entailed by the note;\n"
    "- contradicted: the claim negates/conflicts with the note (incl. wrong laterality or location);\n"
    "- unsupported: the claim is absent from the note (cannot be confirmed from it).\n"
    "faithfulness = supported / (supported + contradicted + unsupported), a number in [0,1].\n"
    "Also set laterality_error=true if the caption states the wrong eye (left/right) or a wrong "
    "anatomic location vs the note, else false.\n"
    "Think briefly FIRST in the 'rationale' field, THEN fill the verdict (reasoning before the "
    "labels improves accuracy).\n"
    'Example — note: "- Macula: drusen (OD)"; caption: "The left macula shows drusen and the disc is pale" → '
    '{"rationale": "note says drusen at the macula but in the RIGHT eye (OD); caption says LEFT eye '
    '= wrong laterality; disc pallor not in note", "supported": ["macula drusen"], '
    '"contradicted": ["left eye"], "unsupported": ["disc pallor"], "laterality_error": true, "faithfulness": 0.33}\n'
    "Reply with ONE JSON object and nothing else."
)
STRICT_SUFFIX = "\n\nIMPORTANT: output ONLY the single JSON object, no explanation, no markdown."

def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Return the FIRST complete JSON object in `raw`, tolerating trailing/fenced garbage that some
    judges emit AFTER the verdict (Yi-1.5 over-generates a stray '}', a repeated token, or a second
    fenced ```json block — a greedy {.*} regex would over-capture to the LAST '}' and fail to parse).
    Scans for the first '{' that `raw_decode` can parse as an object; ignores anything after it."""
    s = raw or ""
    dec = json.JSONDecoder()
    start = 0
    while True:
        i = s.find("{", start)
        if i < 0:
            return None
        try:
            obj, _ = dec.raw_decode(s, i)
        except json.JSONDecodeError:
            start = i + 1
            continue
        if isinstance(obj, dict):
            return obj
        start = i + 1


@dataclass
class JudgeRequest:
    sample_id: str
    source_fields_text: str
    caption: str


def render_fields(fields: list[tuple[str, str, str]]) -> str:
    """Render documented_region_note_fields output as the '- label: value' block."""
    return "\n".join(f"- {label}: {value}" for label, _key, value in fields)


def _is_oom_error(torch_mod: Any, exc: Exception) -> bool:
    oom = getattr(torch_mod, "OutOfMemoryError", ())
    return isinstance(exc, oom) or "out of memory" in str(exc).lower()


def _coerce_verdict(raw: str) -> dict[str, Any]:
    obj = _extract_json_object(raw)
    if obj is None:
        return {"faithfulness": None, "parse_error": True, "raw": (raw or "")[:400]}
    out: dict[str, Any] = {}
    for key in ("supported", "contradicted", "unsupported"):
        val = obj.get(key, [])
        out[key] = [str(x) for x in val] if isinstance(val, list) else [str(val)]
    out["laterality_error"] = bool(obj.get("laterality_error", False))
    if obj.get("rationale"):
        out["rationale"] = str(obj.get("rationale"))[:500]  # CoT (kept for audit; not aggregated)
    f = obj.get("faithfulness")
    try:
        out["faithfulness"] = max(0.0, min(1.0, float(f)))
    except (TypeError, ValueError):
        out["faithfulness"] = None
        out["parse_error"] = True
    return out


class LocalFaithfulnessJudge:
    def __init__(
        self,
        model_name: str = DEFAULT_JUDGE_MODEL,
        device_map: str = "",
        load_in_4bit: bool = False,
        dtype: str = "auto",
        max_new_tokens: int = 256,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.torch = require("torch")
        transformers = require("transformers")

        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if device_map:
            model_kwargs["device_map"] = device_map
        dtype_map = {"bfloat16": self.torch.bfloat16, "float16": self.torch.float16, "float32": self.torch.float32}
        dk = str(dtype or "auto").strip().lower()
        if dk != "auto" and dk in dtype_map:
            model_kwargs["torch_dtype"] = dtype_map[dk]
        elif self.torch.cuda.is_available():
            model_kwargs["torch_dtype"] = self.torch.bfloat16
        if load_in_4bit and hasattr(transformers, "BitsAndBytesConfig"):
            model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.torch.bfloat16 if self.torch.cuda.is_available() else self.torch.float32,
                bnb_4bit_use_double_quant=True,
            )

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if not device_map and self.torch.cuda.is_available():
            self.model = self.model.to("cuda")
        self.model.eval()
        self.disable_thinking = "qwen3" in model_name.lower()

    def _prompt_text(self, request: JudgeRequest, strict: bool = False) -> str:
        user = (
            f"Source exam note (ground truth):\n{request.source_fields_text}\n\n"
            f"Generated caption:\n{request.caption}\n\n"
            'Return JSON: {"rationale": "<brief reasoning>", "supported": [...], '
            '"contradicted": [...], "unsupported": [...], "laterality_error": <true|false>, '
            '"faithfulness": <0.0-1.0>}'
        )
        if strict:
            user += STRICT_SUFFIX
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        if self.disable_thinking:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                pass
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _raw_batch(self, requests: list[JudgeRequest], strict: bool) -> list[str]:
        # Always GREEDY (deterministic) — reproducible verdicts. `strict` only changes the
        # prompt (a "JSON only" suffix) for the parse-failure retry.
        texts = [self._prompt_text(r, strict=strict) for r in requests]
        inputs = self.tokenizer(texts, padding=True, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "do_sample": False,
        }
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        width = int(inputs["input_ids"].shape[-1])
        return [self.tokenizer.decode(o[width:], skip_special_tokens=True) for o in outputs]

    def _gen_with_oom_retry(self, requests: list[JudgeRequest], strict: bool) -> list[str]:
        try:
            return self._raw_batch(requests, strict)
        except (Exception,) as exc:
            if not _is_oom_error(self.torch, exc):
                raise
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            if len(requests) == 1:
                return [""]
            mid = len(requests) // 2
            return self._gen_with_oom_retry(requests[:mid], strict) + self._gen_with_oom_retry(requests[mid:], strict)

    def judge_batch(self, requests: list[JudgeRequest]) -> list[dict[str, Any]]:
        if not requests:
            return []
        raws = self._gen_with_oom_retry(requests, strict=False)
        verdicts = [_coerce_verdict(r) for r in raws]
        # One DETERMINISTIC (greedy) retry with a stricter "JSON only" prompt for parse failures.
        retry_idx = [i for i, v in enumerate(verdicts) if v.get("parse_error")]
        if retry_idx:
            retry_raws = self._gen_with_oom_retry([requests[i] for i in retry_idx], strict=True)
            for i, raw in zip(retry_idx, retry_raws):
                verdicts[i] = _coerce_verdict(raw)
        for v, req in zip(verdicts, requests):
            v["id"] = req.sample_id
            v["judge"] = self.model_name  # which panel member produced this verdict
        return verdicts
