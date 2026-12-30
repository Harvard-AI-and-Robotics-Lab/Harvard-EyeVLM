#!/usr/bin/env python3
"""Rule-based fundus caption construction.

Library module — provides `build_prompt_context()` and `build_caption()` used
by `build_captioning_dataset.py`. The standalone CLI that previously lived
here (a flat-CSV caption generator with its own train/val split) was removed;
the canonical entry point is `build_captioning_dataset.py`.
"""
from __future__ import annotations

from caption_utils import (
    DEMOGRAPHIC_MODES,
    DEVICE_MODES,
    EXTENDED_DEMOGRAPHIC_MODES,
    METADATA_MODES,
    OPENER_STYLES,
    _caption_key,
    _clean,
    _demographic_phrase,
    _device_phrase,
    _ensure_terminal_punctuation,
    _extended_demographic_phrase,
    _field,
    _is_missing,
    _is_normal_text,
    _likely_pathology,
    _normalize_finding_text,
    _polish_value,
    _sentence_case,
    _split_eye,
    _stable_choice,
    _truncate_sentence,
)


def _validate_metadata(metadata: str) -> str:
    if metadata not in METADATA_MODES:
        raise ValueError(
            "metadata must be one of: " + ", ".join(sorted(METADATA_MODES))
        )
    return metadata


def _opener(row: dict[str, str], eye_txt: str, opener_style: str) -> str:
    if opener_style not in OPENER_STYLES:
        raise ValueError(f"opener_style must be one of: {', '.join(OPENER_STYLES)}")

    if opener_style == "fixed":
        template = "Fundus photograph of the {eye}."
    else:
        templates = (
            "Fundus photograph of the {eye}.",
            "Fundus imaging of the {eye}.",
            "Retinal fundus photograph of the {eye}.",
            "Fundus view of the {eye}.",
            "Fundus image of the {eye}.",
            "Retinal fundus image of the {eye}.",
            "Posterior segment fundus photograph of the {eye}.",
            "Posterior pole fundus photograph of the {eye}.",
            "Fundus examination image of the {eye}.",
            "Retinal image of the {eye}.",
            "Posterior segment image of the {eye}.",
            "Clinical fundus photograph of the {eye}.",
            "Ocular fundus photograph of the {eye}.",
            "Retinal photograph of the {eye}.",
            "Funduscopic image of the {eye}.",
            "Fundus camera image of the {eye}.",
            "Fundus capture of the {eye}.",
            "Retinal fundus view of the {eye}.",
            "Posterior segment view of the {eye}.",
            "Fundus exam photograph of the {eye}.",
        )
        key = _caption_key(row)
        template = _stable_choice(templates, key, "opener")

    return template.format(eye=eye_txt)


def _missing_findings_sentence(row: dict[str, str], opener_style: str) -> str:
    if opener_style == "fixed":
        return "No fundus findings were recorded."
    return _stable_choice(
        (
            "No fundus findings were recorded.",
            "No fundus abnormalities were documented.",
            "No fundus findings were documented.",
            "No posterior segment findings were recorded.",
            "No retinal findings were documented.",
            "No abnormal fundus findings were recorded.",
        ),
        _caption_key(row),
        "missing_findings",
    )


def _normal_summary_sentence(row: dict[str, str], opener_style: str) -> str:
    if opener_style == "fixed":
        return "Disc, macula, vessels, and periphery appear normal."
    return _stable_choice(
        (
            "Disc, macula, vessels, and periphery appear normal.",
            "No abnormality is described in the disc, macula, vessels, or periphery.",
            "The disc, macula, retinal vessels, and periphery are described as normal.",
            "The documented disc, macula, vessels, and peripheral retina appear normal.",
            "No abnormal findings are documented for the disc, macula, vessels, or periphery.",
            "The optic disc, macula, retinal vessels, and periphery are unremarkable.",
        ),
        _caption_key(row),
        "normal_summary",
    )


def _partial_normal_tail(row: dict[str, str], opener_style: str) -> str:
    if opener_style == "fixed":
        return "Other structures appear normal."
    return _stable_choice(
        (
            "Other structures appear normal.",
            "Remaining described structures appear normal.",
            "The remaining documented structures appear normal.",
            "Other documented structures are described as normal.",
            "No additional abnormality is described in the remaining structures.",
            "The remaining fundus structures appear normal.",
        ),
        _caption_key(row),
        "partial_normal_tail",
    )


def build_prompt_context(
    row: dict[str, str],
    metadata: str = "both",
    opener_style: str = "fixed",
) -> str:
    metadata = _validate_metadata(metadata)

    _, eye_txt = _split_eye(row)
    include_demographic = metadata in DEMOGRAPHIC_MODES
    include_extended = metadata in EXTENDED_DEMOGRAPHIC_MODES
    include_device = metadata in DEVICE_MODES

    context = _opener(row, eye_txt, opener_style)

    device = _device_phrase(row) if include_device else ""
    if device:
        context = context.rstrip(".") + ", " + device + "."
    if include_demographic:
        demo = (
            _extended_demographic_phrase(row)
            if include_extended
            else _demographic_phrase(row)
        )
        if demo:
            context = context.rstrip() + " " + demo
    return context


def build_caption(
    row: dict[str, str],
    max_chars: int,
    metadata: str = "both",
    opener_style: str = "fixed",
) -> tuple[str, bool]:
    _validate_metadata(metadata)

    suffix, eye_txt = _split_eye(row)
    disc = _polish_value(_field(row, f"fundus_disc.{suffix}"))
    macula = _polish_value(_field(row, f"fundus_macula.{suffix}"))
    vessels = _polish_value(_field(row, f"fundus_vessels.{suffix}"))
    periph = _polish_value(_field(row, f"fundus_periph.{suffix}"))

    findings: list[str] = []
    normal_count = 0
    total_present = 0

    def add_finding(label: str, value: str) -> None:
        nonlocal normal_count, total_present
        if _is_missing(value):
            return
        total_present += 1
        if _is_normal_text(value):
            normal_count += 1
            return
        findings.append(f"{label} shows {_normalize_finding_text(value)}")

    add_finding("the optic disc", disc)
    add_finding("the macula", macula)
    add_finding("retinal vessels", vessels)
    add_finding("the peripheral retina", periph)

    if total_present == 0:
        text = _missing_findings_sentence(row, opener_style)
    elif not findings:
        text = _normal_summary_sentence(row, opener_style)
    else:
        details = "; ".join(findings)
        if normal_count > 0:
            text = details + "; " + _partial_normal_tail(row, opener_style)
        else:
            text = details + "."

    text = text.replace("retinal vessels shows", "retinal vessels show")
    text = text.replace("the optic disc shows No ", "the optic disc shows no ")
    text = text.replace("the macula shows No ", "the macula shows no ")
    text = text.replace(". the ", ". The ")
    text = text.replace("The optic disc shows Not dilated", "The optic disc is not dilated")
    text = text.replace("..", ".")
    text = _clean(text)
    text = _sentence_case(text)
    text = _truncate_sentence(text, max_chars)
    text = _ensure_terminal_punctuation(text)

    likely_path = any(
        _likely_pathology(x)
        for x in (disc, macula, vessels, periph)
        if not _is_missing(x)
    )
    return text, likely_path
