#!/usr/bin/env python3
"""Prompt templates and output validation for local LLM caption rewriting."""

from __future__ import annotations

import re

from caption_utils import (
    _clean,
    _field,
    _is_missing,
    _split_eye,
)


DEFAULT_LLM_PROMPT_MODE = "fields"
LLM_PROMPT_MODES = ("fields", "draft")
LLM_PROMPT_VERSION = "ophthalmology_fields_or_draft_v3"

SYSTEM_PROMPT = (
    "You are an ophthalmology expert preparing concise VLM training target "
    "captions from structured fundus exam notes."
)

FIELDS_FEW_SHOT_EXAMPLES = """Examples:

Input:
Raw fields:
- optic disc: normal
- macula: drusen, no fluid
- retinal vessels: normal
- peripheral retina: attached
Output:
The macula shows drusen without fluid; the remaining fundus structures appear normal.

Input:
Raw fields:
- optic disc: normal
- macula: normal
- retinal vessels: normal
- peripheral retina: normal
Output:
The optic disc, macula, retinal vessels, and peripheral retina appear normal.
"""

DRAFT_FEW_SHOT_EXAMPLES = """Examples:

Input:
Raw fields:
- optic disc: normal
- macula: drusen, no fluid
- retinal vessels: normal
- peripheral retina: attached
Rule-based draft: The macula shows Drusen, no fluid, Other structures appear normal.
Output:
The macula shows drusen without fluid; other structures appear normal.

Input:
Raw fields:
- optic disc: normal
- macula: normal
- retinal vessels: normal
- peripheral retina: normal
Rule-based draft: Disc, macula, vessels, and periphery appear normal.
Output:
The optic disc, macula, retinal vessels, and peripheral retina appear normal.
"""

FIELDS_PROMPT_RULES = (
    "Write one clinically coherent fundus caption from the structured exam fields.\n"
    "Rules:\n"
    "- Output only the final caption.\n"
    "- Do not include a fundus photograph/image/imaging opener.\n"
    "- Preserve the documented clinical meaning.\n"
    "- Do not invent findings, diagnoses, severity, treatment, or uncertainty.\n"
    "- Keep the anatomy order: optic disc, macula, retinal vessels, peripheral retina.\n"
    "- Keep common ophthalmology terminology and abbreviations when clinically meaningful.\n"
    "- Describe only structures listed in Raw fields.\n"
    "- Ignore structures that are not listed in Raw fields."
)

DRAFT_PROMPT_RULES = (
    "Rewrite the rule-based draft into one clinically coherent caption.\n"
    "Rules:\n"
    "- Output only the final caption.\n"
    "- Do not include a fundus photograph/image/imaging opener.\n"
    "- Preserve the documented clinical meaning.\n"
    "- Do not invent findings, diagnoses, severity, treatment, or uncertainty.\n"
    "- Keep the anatomy order: optic disc, macula, retinal vessels, peripheral retina.\n"
    "- Keep common ophthalmology terminology and abbreviations when clinically meaningful.\n"
    "- Use the rule-based draft as the anchor, and use raw fields only to improve grammar and completeness.\n"
    "- Ignore structures that are not listed in Raw fields."
)

OPENER_PREFIXES = (
    "fundus photograph",
    "fundus imaging",
    "fundus image",
    "fundus view",
    "fundus examination image",
    "fundus exam photograph",
    "fundus camera image",
    "fundus capture",
    "retinal fundus photograph",
    "retinal fundus image",
    "retinal fundus view",
    "retinal photograph",
    "retinal image",
    "posterior segment fundus photograph",
    "posterior segment image",
    "posterior segment view",
    "posterior pole fundus photograph",
    "clinical fundus photograph",
    "ocular fundus photograph",
    "funduscopic image",
)

PROMPT_LEAKAGE_PATTERNS = (
    r"\brule-based draft\b",
    r"\braw fields\b",
    r"\bfinal caption\b",
    r"\bprompt rules\b",
    r"\boutput only\b",
    r"\bsystem:",
    r"\buser:",
    r"\bassistant:",
    r"\byou are an ophthalmology expert\b",
    r"\bas an ai\b",
    r"\bi cannot\b",
    r"<think>",
)

MISSINGNESS_OUTPUT_PATTERNS = (
    r"\bnot\s+recorded\b",
    r"\bnot\s+documented\b",
    r"\bnot\s+available\b",
    r"\bunavailable\b",
    r"\bnot\s+provided\b",
    r"\bno\s+fundus\s+findings\s+were\s+recorded\b",
)

FUNDUS_FIELD_SPECS = (
    ("optic disc", "disc", "fundus_disc"),
    ("macula", "macula", "fundus_macula"),
    ("retinal vessels", "vessels", "fundus_vessels"),
    ("peripheral retina", "periphery", "fundus_periph"),
)


def validate_llm_prompt_mode(prompt_mode: str) -> str:
    mode = str(prompt_mode or "").strip().lower()
    if not mode:
        return DEFAULT_LLM_PROMPT_MODE
    if mode not in LLM_PROMPT_MODES:
        raise ValueError(f"llm prompt mode must be one of: {', '.join(LLM_PROMPT_MODES)}")
    return mode


def _note_value(row: dict[str, str], key: str) -> str:
    value = _field(row, key)
    if not value or _is_missing(value):
        return ""
    return _clean(value)


def documented_fundus_fields(row: dict[str, str]) -> list[tuple[str, str, str]]:
    """Non-missing note fields for the row's matched eye.

    Returns (prompt label, key label, cleaned value). The key label is stable
    and intentionally excludes laterality so target-caption generation can be
    reused between left/right-eye records with the same clinical notes.
    """
    suffix, _eye_txt = _split_eye(row)
    fields: list[tuple[str, str, str]] = []
    for prompt_label, key_label, base_name in FUNDUS_FIELD_SPECS:
        value = _note_value(row, f"{base_name}.{suffix}")
        if value:
            fields.append((prompt_label, key_label, value))
    return fields


def target_caption_input_key(row: dict[str, str]) -> tuple[tuple[str, str], ...]:
    """Dedup key for target-caption generation.

    Uses only documented clinical note text in anatomy order. It excludes eye
    laterality, image path, patient/date, demographics, and device metadata.
    """
    return tuple(
        (key_label, value.lower())
        for _prompt_label, key_label, value in documented_fundus_fields(row)
    )


def has_target_caption_input(row: dict[str, str]) -> bool:
    return bool(target_caption_input_key(row))


def build_llm_user_prompt(
    row: dict[str, str],
    rule_caption: str,
    prompt_mode: str = DEFAULT_LLM_PROMPT_MODE,
) -> str:
    mode = validate_llm_prompt_mode(prompt_mode)
    fields = documented_fundus_fields(row)
    if not fields:
        raise ValueError("Cannot build LLM target-caption prompt without fundus note fields")
    field_lines = "\n".join(f"- {label}: {value}" for label, _key_label, value in fields)
    if mode == "draft":
        return (
            f"{DRAFT_FEW_SHOT_EXAMPLES}\n"
            f"{DRAFT_PROMPT_RULES}\n\n"
            "Now rewrite this record.\n"
            f"Raw fields:\n{field_lines}\n"
            f"Rule-based draft: {rule_caption}\n"
            "Output:"
        )

    return (
        f"{FIELDS_FEW_SHOT_EXAMPLES}\n"
        f"{FIELDS_PROMPT_RULES}\n\n"
        "Now write a caption for this record.\n"
        f"Raw fields:\n{field_lines}\n"
        "Output:"
    )


def clean_generated_caption(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:text)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    cleaned = re.sub(r"^(?:output|caption|final caption)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    if "\n" in cleaned:
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        cleaned = lines[0] if lines else ""
    cleaned = cleaned.strip(" \"'")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = _clean(cleaned)
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def invalid_caption_reason(caption: str, max_chars: int) -> str:
    if not caption:
        return "empty"
    if len(caption) > max_chars:
        return "too_long"
    lowered = caption.lower().strip()
    if any(lowered.startswith(prefix) for prefix in OPENER_PREFIXES):
        return "image_opener"
    for pattern in PROMPT_LEAKAGE_PATTERNS:
        if re.search(pattern, lowered):
            return "prompt_leakage"
    for pattern in MISSINGNESS_OUTPUT_PATTERNS:
        if re.search(pattern, lowered):
            return "missingness_language"
    if len(caption.split()) < 3:
        return "too_short"
    return ""
