#!/usr/bin/env python3
"""Region-by-region note prompt and validation for the report targets."""

from __future__ import annotations

import re

from caption_utils import (
    _field,
    _is_missing,
    _is_normal_text,
    _polish_value,
    _split_eye,
)
from llm_prompting import (
    MISSINGNESS_OUTPUT_PATTERNS,
    OPENER_PREFIXES,
    PROMPT_LEAKAGE_PATTERNS,
    FUNDUS_FIELD_SPECS,
)


REGION_NOTE_LLM_PROMPT_MODE = "region_note"
REGION_NOTE_LLM_PROMPT_VERSION = "region_note_only_v1"

REGION_NOTE_SYSTEM_PROMPT = (
    "You are an ophthalmology expert writing concise VLM training target "
    "captions from structured fundus exam notes."
)

REGION_NOTE_PROMPT_RULES = (
    "Write a natural clinical target caption using only the listed fundus exam fields.\n"
    "Rules:\n"
    "- Output only the final caption.\n"
    "- Use only clinical note content from the listed fields; exclude all non-clinical metadata.\n"
    "- Preserve every listed clinical finding and do not invent diagnoses, severity, treatment, or uncertainty.\n"
    "- Preserve measurements, clock-hour locations, stability statements, and negated findings when present.\n"
    "- Keep the anatomy order: optic disc, macula, retinal vessels, peripheral retina.\n"
    "- Do not describe unlisted structures, and do not say missing or unlisted structures are normal.\n"
    "- Use full clinical terms instead of abbreviations when an expansion is known.\n"
    "- Write one to three concise sentences, no bullet points."
)

METADATA_LEAKAGE_PATTERNS = (
    r"\bpatient\b",
    r"\bage(?:d)?\b",
    r"\byear[- ]old\b",
    r"\bmale\b",
    r"\bfemale\b",
    r"\bhispanic\b",
    r"\brace\b",
    r"\bethnicity\b",
    r"\bleft eye\b",
    r"\bright eye\b",
    r"\bdevice\b",
    r"\bmanufacturer\b",
    r"\bmodel\b",
    r"\bfield of view\b",
    r"\bacquired\s+(?:using|with|by|from)\b",
    r"\boptos\b",
    r"\bzeiss\b",
    r"\btopcon\b",
    r"\bvisucam\b",
    r"\bclarus\b",
    r"\bsilverstone\b",
    r"\bcalifornia\b",
)

ALL_NORMAL_PATTERNS = (
    r"\boptic disc, macula, retinal vessels, and peripheral retina (?:appear|are|is) (?:normal|unremarkable)\b",
    r"\bdisc, macula, vessels, and periphery (?:appear|are|is) (?:normal|unremarkable)\b",
    # Same sentence only, and the structures must be the object ("no abnormalities in the macula"):
    # "The retinal vessels show no abnormalities. The peripheral retina ..." is not an all-normal claim.
    r"\bno abnormal(?:ity|ities| findings) (?:in|of) the (?:optic )?(?:disc|macula|vessels|periphery|peripheral retina)"
    r"[^.;]*\b(?:and|or)\b[^.;]*\b(?:disc|macula|vessels|periphery|peripheral retina)\b",
)

FIELD_ALIASES = {
    "disc": (
        r"optic disc",
        r"disc",
        r"optic nerve",
        r"nerve",
    ),
    "macula": (
        r"macula",
        r"macular",
    ),
    "vessels": (
        r"retinal vessels",
        r"vessels",
    ),
    "periphery": (
        r"peripheral retina",
        r"periphery",
    ),
}
NORMAL_CLAIM_PATTERN = re.compile(
    r"\b(?:normal|unremarkable|within normal limits)\b"
)
NORMAL_CLAIM_EXCEPTION = re.compile(r"\b(?:except|apart from|other than|aside from|but|unremarkable for)\b")

# (label, source pattern, caption pattern). Caption patterns accept the usual clinical synonyms so a
# correct paraphrase ("edematous", "pale disc", "new vessels") is not rejected. Negated mentions
# ("no hemorrhage") are handled by `_is_negated`, not by separate labels.
SOURCE_FINDING_PATTERNS = (
    ("choroidal_hyperpigmentation", r"\b(?:choroid\w*\s+)?hyperpig\w*\b", r"\bhyperpig\w*\b"),
    ("choroidal_nevus", r"\bnev(?:us|i)\b", r"\bnev(?:us|i)\b"),
    ("drusen", r"\bdrusen\b", r"\bdruse[ns]?\b"),
    ("white_without_pressure", r"\bwhite[- ]without[- ]pressure\b", r"\bwhite[- ]without[- ]pressure\b"),
    ("cotton_wool_spots", r"\bcotton[- ]wool spots?\b", r"\bcotton[- ]wool spots?\b"),
    ("retinal_detachment", r"\b(?:detached|detachments?)\b", r"\bdetach\w*\b"),
    ("retinal_break", r"\bbreaks?\b", r"\b(?:breaks?|tears?|torn|holes?)\b"),
    ("retinal_tear", r"\btears?\b", r"\b(?:tears?|torn)\b"),
    ("retinal_hole", r"\bholes?\b", r"\bholes?\b"),
    ("hemorrhage", r"\b(?:hemorrhag|haemorrhag)\w*\b|\bhemes?\b", r"\b(?:hemorrhag|haemorrhag)\w*\b"),
    ("retinal_whitening", r"\bwhitening\b", r"\bwhit(?:ening|ened)\b"),
    ("attenuation", r"\battenuat\w*\b", r"\battenuat\w*\b"),
    ("thinning", r"\bthinning\b", r"\bthin(?:ning|ned)?\b"),
    (
        "retinal_pigment_epithelium",
        r"\bretinal pigment epithelium\b",
        r"\bretinal pigment epitheli\w*\b",
    ),
    ("epiretinal_membrane", r"\bepiretinal membrane\b", r"\bepiretinal membranes?\b"),
    ("subretinal_fluid", r"\bsubretinal fluid\b", r"\bsubretinal fluid\b"),
    ("intraretinal_fluid", r"\bintraretinal fluid\b", r"\bintraretinal fluid\b"),
    ("edema", r"\bo?edema\b", r"\bo?edema\w*\b|\bswollen\b|\bswelling\b"),
    ("exudate", r"\bexudat\w*\b", r"\bexudat\w*\b"),
    ("atrophy", r"\batroph\w*\b", r"\batroph\w*\b"),
    ("scar", r"\bscar\w*\b", r"\bscar\w*\b"),
    ("pallor", r"\bpallor\b", r"\b(?:pallor|pale)\b"),
    ("shunt", r"\bshunt\w*\b", r"\bshunt\w*\b"),
    ("neovascularization", r"\bneovascularization\b", r"\bneovascular\w*\b|\bnew (?:blood )?vessels?\b"),
    ("microaneurysms", r"\bmicroaneurysms?\b", r"\bmicroaneurysms?\b"),
    ("photocoagulation", r"\bphotocoagulation\b", r"\bphotocoagulation\b"),
    ("scleral_buckle", r"\bscleral buckle\b", r"\bscleral buckle\b"),
    ("stable", r"\bstable\b", r"\b(?:stable|unchanged)\b"),
)

EXAM_METHOD_OUTPUT_PATTERNS = (
    r"\bscleral depress\w*(?: examination)?\b",
)

# Clock times (3:30) or plain numbers, allowed to touch units/letters ("12mm", "3x3", "~3oc").
SOURCE_NUMBER_PATTERN = re.compile(r"(?<![\d.:])(?:\d{1,2}:\d{2}|\d+(?:\.\d+)?)(?![\d:])")
# Numbers in the source that carry no clinical content and need not be restated: years ("2011") and
# the option codes of the ocular-oncology form ("Measured from: BASE 2", "Shape: DOME 1").
NON_CLINICAL_NUMBER_PATTERNS = (
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(r"\b(\d+)\s*d lens\b"),  # examination lens power ("with 90D lens")
    re.compile(
        r"\b(?:base|apex|no|yes|none|minimal|mild|moderate|marked|dome|mushroom|diffuse|flat|"
        r"lobulated|irregular|collar[- ]button)\s+(\d)\b"
    ),
)
NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "single": "1",
    "half": "0.5", "third": "3", "quarter": "4", "eighth": "8",
}
CIRCUMFERENTIAL_PATTERN = re.compile(r"\b(?:circumferential\w*|all around|for 360)\b")

EXPANDABLE_OUTPUT_ABBREVIATIONS = {
    "ERM",
    "DBH",
    "DBHS",
    "PVR",
    "RPE",
    "NVE",
    "MA",
    "MAS",
    "PED",
    "IRF",
    "SRF",
    "NVD",
    "NV",
    "IRH",
    "WWP",
    "PPA",
    "CHRPE",
    "CRS",
    "PRP",
    "SRH",
    "CWS",
    "CME",
    "IRMA",
    "WWOP",
    "CNVM",
    "TRD",
    "RRD",
    "BRVO",
    "CRVO",
    "BRAO",
    "NVI",
    "FTMH",
    "PVD",
    "VMT",
    "CSME",
    "SDE",
    "SB",
    "RNFL",
    "ONH",
    "GA",
    "NRR",
    "HST",
    "NCS",
    "PRH",
    "VH",
    "CRA",
    "AV",
    "RD",
}


def _note_value(row: dict[str, str], key: str) -> str:
    raw = _field(row, key)
    if not raw or _is_missing(raw):
        return ""
    return _polish_value(raw)


def documented_region_note_fields(row: dict[str, str]) -> list[tuple[str, str, str]]:
    suffix, _eye_txt = _split_eye(row)
    fields: list[tuple[str, str, str]] = []
    for prompt_label, key_label, base_name in FUNDUS_FIELD_SPECS:
        value = _note_value(row, f"{base_name}.{suffix}")
        if value:
            fields.append((prompt_label, key_label, value))
    return fields


def build_region_note_llm_user_prompt(row: dict[str, str], rule_caption: str = "") -> str:
    fields = documented_region_note_fields(row)
    if not fields:
        raise ValueError("Cannot build region-note prompt without fundus note fields")
    field_lines = "\n".join(f"- {label}: {value}" for label, _key_label, value in fields)
    return (
        f"{REGION_NOTE_PROMPT_RULES}\n\n"
        "Now write the target caption for this record.\n"
        f"Listed fundus exam fields:\n{field_lines}\n"
        "Caption:"
    )


def region_note_source_has_abnormal_field(row: dict[str, str]) -> bool:
    return any(
        not _region_note_field_is_normal(value)
        for _prompt_label, _key_label, value in documented_region_note_fields(row)
    )


def _caption_is_all_normal(caption: str) -> bool:
    lowered = caption.lower()
    return any(re.search(pattern, lowered) for pattern in ALL_NORMAL_PATTERNS)


def _unexpanded_abbreviation(caption: str) -> str:
    for token in sorted(EXPANDABLE_OUTPUT_ABBREVIATIONS):
        if re.search(rf"\b{re.escape(token)}\b", caption):
            return token
    return ""


def _field_normal_claim(caption: str, key_label: str) -> bool:
    aliases = FIELD_ALIASES.get(key_label, ())
    if not aliases:
        return False
    alias_pattern = re.compile(r"\b(?:" + "|".join(aliases) + r")\b")
    for clause in re.split(r"[.;,]", caption.lower()):
        # "unremarkable except for dot blot hemorrhages" is not a normal claim.
        if NORMAL_CLAIM_EXCEPTION.search(clause):
            continue
        if alias_pattern.search(clause) and NORMAL_CLAIM_PATTERN.search(clause):
            return True
    return False


def _remaining_normal_claim(caption: str) -> bool:
    return bool(
        re.search(
            r"\b(?:the\s+)?(?:remaining|other)(?:\s+(?:documented|described|fundus))*\s+structures?\s+"
            r"(?:(?:appear|are|is)\s+(?:normal|unremarkable)|"
            r"(?:are|is)\s+described as\s+(?:normal|unremarkable)|"
            r"described as\s+(?:normal|unremarkable))\b",
            caption.lower(),
        )
        or re.search(
            r"\bno additional abnormalit(?:y|ies) (?:is |are )?described in the remaining structures\b",
            caption.lower(),
        )
    )


def _field_documented_as_normal(caption: str, key_label: str) -> bool:
    if _field_normal_claim(caption, key_label):
        return True
    aliases = FIELD_ALIASES.get(key_label, ())
    if not aliases:
        return False
    alias_pattern = re.compile(r"\b(?:" + "|".join(aliases) + r")\b")
    for sentence in re.split(r"[.;]", caption.lower()):
        alias_match = alias_pattern.search(sentence)
        normal_match = NORMAL_CLAIM_PATTERN.search(sentence)
        if alias_match and normal_match and normal_match.start() < alias_match.start():
            return True
    return False


def _missing_normal_field(caption: str, fields: list[tuple[str, str, str]]) -> str:
    # Relaxed: do NOT reject a caption merely for failing to explicitly restate
    # every normal field. Omitting "everything else is normal" is incompleteness,
    # not a faithfulness violation — and the rigid phrasing matcher rejected many
    # correct LLM captions in favour of templates. Faithfulness is still enforced
    # by missing_source_finding (no dropped abnormal findings) plus the
    # all_normal/field_normal abnormal-source contradiction checks.
    return ""


NEGATION_CUE = re.compile(
    r"\b(?:no|not|nor|neither|without|w/o|negative for|free of|absence of|absent|denies|"
    r"no evidence of|unremarkable for|lack\w*|devoid of)\b"
)
DISJUNCTION = re.compile(r"\b(?:or|nor)\b")
# Finding names that themselves contain a cue word, masked before negation scope is checked.
NEGATION_CUE_MASKS = (re.compile(r"\bwhite[- ]without[- ]pressure\b"),)
LIST_ITEM_MAX_WORDS = 4
# Status words qualify the whole field ("no tear/break, stable"), never the negated list before them.
STATUS_WORD = re.compile(r"(?:stable|unchanged|improv\w*|resolv\w*)\b")


def _is_negated(text: str, start: int) -> bool:
    """True if the mention starting at `text[start]` sits inside a negation's scope.

    Scope = from the cue to the end of its comma-delimited item. It carries across commas only for a
    disjunctive list of short items ("no holes, tears, or retinal detachment"); a plain comma list
    starts a new statement ("no disc hemorrhage, peripapillary atrophy" — the atrophy is present).
    A period, semicolon or opening parenthesis always ends the scope.

    "No pallor, edema, hyperemia" and "No hemorrhage, drusen" have the same shape but opposite
    meanings, so plain comma lists are deliberately read as positive: the validator then only asks
    the caption to mention the term (any polarity), whereas a wrong negated reading would let a
    caption call a field with drusen normal.
    """
    if STATUS_WORD.match(text, start):
        return False
    boundary = r"(?<!\d)\.|\.(?!\d)|[;(]"
    before = re.split(boundary, text[:start])[-1]
    after = re.split(boundary, text[start:])[0]
    for mask in NEGATION_CUE_MASKS:
        before = mask.sub("finding", before)
    parts = before.split(",")
    if NEGATION_CUE.search(parts[-1]):
        return True
    # Walk back over short list items to the cue item.
    closed = False  # an earlier item already held the list's "or"
    for part in reversed(parts[:-1]):
        if NEGATION_CUE.search(part):
            break
        if len(part.split()) > LIST_ITEM_MAX_WORDS:
            return False
        closed = closed or bool(DISJUNCTION.search(part))
    else:
        return False  # no cue item before this one
    current = parts[-1] + after.split(",")[0]
    if DISJUNCTION.search(current):  # "..., or retinal detachment", "..., holes or tears"
        return True
    # A later "or" keeps the list open ("no holes, tears, or ..."), unless one already closed it
    # ("no tears, holes, or detachment, choroidal nevus" — the nevus is a new statement).
    later = after.split(",")[1:LIST_ITEM_MAX_WORDS + 1]
    return not closed and any(DISJUNCTION.search(item) for item in later)


def _positive_mention(pattern: str, text: str) -> bool:
    return any(not _is_negated(text, m.start()) for m in re.finditer(pattern, text))


def _negated_only(pattern: str, text: str) -> bool:
    matches = list(re.finditer(pattern, text))
    return bool(matches) and all(_is_negated(text, m.start()) for m in matches)


NORMAL_WORD = re.compile(r"\b(?:normal|nl|wnl|within normal limits|unremarkable|healthy)\b")
NORMAL_DESCRIPTOR_PATTERNS = (
    re.compile(r"(?:sharp|crisp|distinct|pink|flat|attached|clear|perfused)(?:[ /&]+(?:and )?"
               r"(?:sharp|crisp|distinct|pink|flat|attached|clear|perfused|margins?|borders?|rims?|color|colour|360))*"),
    re.compile(r"(?:good|positive|present|normal|bright|\+)?\s*(?:foveal (?:light )?reflex|flr)"),
)
NORMAL_CLAUSE_BLOCKERS = re.compile(r"\b(?:abnormal\w*|except|but|with|blunted|absent|decreased|poor|dull)\b")
EXAM_METHOD_CLAUSE = re.compile(r"\b(?:scleral depress\w*|examination (?:is |was )?performed|exam(?:ined)? with|\d+\s*d lens)\b")


def _region_note_field_is_normal(value: str) -> bool:
    """True when every clause of the field is a normal descriptor or a negated finding.

    Catches clinician shorthand the base matcher misses ("Sharp margins, color WNL, no
    neovascularization of the disc", "Good FLR, normal central pigmentation"), so a caption that
    calls such a field normal is not rejected as contradicting an abnormal source. Judged clause by
    clause: the base `_is_normal_text` calls a whole field normal when it merely starts with "No ..."
    ("No neovascularization of the disc, diffuse pallor"), so it is only applied per clause here.
    """
    text = value.lower()
    # Negation is decided on the whole field so list scope survives ("no tears, holes, or detachment").
    if any(_positive_mention(src, text) for _l, src, _c in SOURCE_FINDING_PATTERNS):
        return False
    clauses = [c.strip() for c in re.split(r"(?<!\d)\.|\.(?!\d)|[,;]", text) if c.strip()]
    if not clauses:
        return False
    for clause in clauses:
        if (NEGATION_CUE.match(clause) and "view" not in clause) or _is_normal_text(clause):
            continue
        if EXAM_METHOD_CLAUSE.search(clause):
            continue  # how the exam was done, not what it found
        if any(re.search(src, clause) for _l, src, _c in SOURCE_FINDING_PATTERNS):
            continue  # a finding word here is negated (checked on the whole field above)
        if NORMAL_CLAUSE_BLOCKERS.search(clause):
            return False
        if not (NORMAL_WORD.search(clause) or any(p.fullmatch(clause) for p in NORMAL_DESCRIPTOR_PATTERNS)):
            return False
    return True


def _drop_number(match: re.Match) -> str:
    # Blank only the number (group 1 when the pattern has one), keep the surrounding words.
    if not match.lastindex:
        return " "
    whole, offset = match.group(0), match.start(0)
    return whole[: match.start(1) - offset] + " " + whole[match.end(1) - offset:]


def _clinical_numbers(text: str) -> set[str]:
    """Clinically meaningful numbers in a SOURCE value, normalised (1.0 -> 1, 4:00 kept as is)."""
    for pattern in NON_CLINICAL_NUMBER_PATTERNS:
        text = pattern.sub(_drop_number, text)
    return {_normalise_number(n) for n in SOURCE_NUMBER_PATTERN.findall(text)}


def _caption_numbers(caption: str) -> set[str]:
    """Every way a caption can state a number: digits, words, clock hours, "circumferential" for 360."""
    numbers = {_normalise_number(n) for n in SOURCE_NUMBER_PATTERN.findall(caption)}
    numbers |= {NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", caption) if w in NUMBER_WORDS}
    if CIRCUMFERENTIAL_PATTERN.search(caption):
        numbers.add("360")
    return numbers


def _normalise_number(token: str) -> str:
    if ":" in token:
        hour, minute = token.split(":")
        return str(int(hour)) if minute == "00" else token  # "7:00" and "7 o'clock" are the same
    return f"{float(token):g}"


def _missing_source_finding(caption: str, fields: list[tuple[str, str, str]]) -> str:
    """First documented positive finding (or clinical number) the caption does not state.

    Negated findings ("no disc hemorrhage") are pertinent negatives: omitting them is incompleteness,
    not unfaithfulness (same reasoning as `_missing_normal_field`), so they are not required here.
    Stating one as present is caught by `_negated_finding_asserted`.
    """
    caption_l = caption.lower()
    caption_numbers = _caption_numbers(caption_l)
    for _prompt_label, key_label, value in fields:
        if _region_note_field_is_normal(value):
            continue
        source_l = value.lower()
        for label, source_pattern, caption_pattern in SOURCE_FINDING_PATTERNS:
            if _positive_mention(source_pattern, source_l) and not re.search(caption_pattern, caption_l):
                return f"{key_label}:{label}"
        for number in sorted(_clinical_numbers(source_l)):
            if number not in caption_numbers:
                return f"{key_label}:number_{number}"
    return ""


def _caption_negates_field(caption: str, value: str) -> bool:
    """The caption explicitly negates every finding of a field that reads abnormal only as a plain list.

    "No edema, hemorrhage, notch" is read as positive by `_is_negated` (see its docstring); a caption
    saying "unremarkable without edema, hemorrhage, or notch" has taken the negated reading, which is
    what the clinician meant, so calling that field normal is not a contradiction.
    """
    source_l, caption_l = value.lower(), caption.lower()
    if not NEGATION_CUE.match(source_l.strip()):
        return False
    labels = [(src, cap) for _l, src, cap in SOURCE_FINDING_PATTERNS if _positive_mention(src, source_l)]
    items = source_l.split(",")
    # Only short list items are ambiguous; "retinal whitening extending from disc into macula" is a statement.
    ambiguous = all(
        any(re.search(src, item) and len(item.split()) <= LIST_ITEM_MAX_WORDS for item in items)
        for src, _cap in labels
    )
    if not labels or not ambiguous:
        return False
    return all(re.search(cap, caption_l) and not _positive_mention(cap, caption_l) for _src, cap in labels)


def _negated_finding_asserted(caption: str, fields: list[tuple[str, str, str]]) -> str:
    """A finding the note only negates ("no subretinal fluid") that the caption states as present.

    Matches the caption with the literal source term, not the widened synonyms: "no acute breaks"
    plus a caption describing an operculated hole is not a contradiction.
    """
    caption_l = caption.lower()
    source_l = " ; ".join(value.lower() for _p, _k, value in fields)
    for label, source_pattern, _caption_pattern in SOURCE_FINDING_PATTERNS:
        # "no other breaks" implies a break is present.
        implies_present = re.search(r"\bno (?:other|further|additional|more)\s+(?:\w+\s+)?" + source_pattern, source_l)
        if implies_present:
            continue
        if _negated_only(source_pattern, source_l) and _positive_mention(source_pattern, caption_l):
            return label
    return ""


def extract_source_entities(value: str) -> set[str]:
    """Clinical finding labels documented as PRESENT in a SOURCE note field value.

    Uses the same `source_pattern`s and negation scope as the caption-generation validator
    (`_missing_source_finding`), so downstream evaluation measures the same notion of
    "documented finding" the dataset was built against. Numbers and negated findings are not
    concepts. Lightweight regex proxy, not a full clinical NER.
    """
    v = (value or "").lower()
    return {label for label, src, _cap in SOURCE_FINDING_PATTERNS if _positive_mention(src, v)}


def extract_caption_entities(caption: str) -> set[str]:
    """Clinical finding labels stated as PRESENT in a generated CAPTION.

    Mirror of `extract_source_entities` using the `caption_pattern`s, so a predicted
    caption and a source note are compared on the same label space (entity F1).
    """
    c = (caption or "").lower()
    return {label for label, _src, cap in SOURCE_FINDING_PATTERNS if _positive_mention(cap, c)}


def source_entities_for_row(row: dict[str, str]) -> set[str]:
    """Union of documented clinical entities across a record's fundus note fields."""
    ents: set[str] = set()
    for _prompt_label, _key_label, value in documented_region_note_fields(row):
        ents |= extract_source_entities(value)
    return ents


_FEEDBACK_SIMPLE = {
    "too_long": "It is too long. Shorten it, keeping every listed finding.",
    "too_short": "It is too short. Describe every listed field.",
    "empty": "It is empty.",
    "image_opener": "Do not open with a phrase about the image or photograph; start with the findings.",
    "prompt_leakage": "Do not repeat the instructions; output only the caption.",
    "missingness_language": "Do not mention missing or unavailable information.",
    "metadata_leakage": "Do not mention the patient, demographics, laterality, the device, or the field of view.",
    "exam_method_context": "Do not mention the examination technique (for example scleral depression).",
    "all_normal_on_abnormal_source": "Do not describe everything as normal: the note documents abnormal findings.",
}


def region_note_feedback_message(reason: str, row: dict[str, str]) -> str:
    """Turn a validator reason into a correction request that quotes the note text it refers to."""
    fields = {key_label: (prompt_label, value) for prompt_label, key_label, value in documented_region_note_fields(row)}
    kind, _, rest = reason.partition(":")
    if kind == "missing_source_finding":
        key_label, _, label = rest.partition(":")
        prompt_label, value = fields.get(key_label, (key_label, ""))
        if label.startswith("number_"):
            what = f'the number "{label[len("number_"):]}" (a measurement, count or clock-hour position)'
        else:
            what = f'the finding "{label.replace("_", " ")}"'
        problem = f'It leaves out {what}, which the {prompt_label} field documents: "{value}".'
    elif kind == "field_normal_on_abnormal_source":
        prompt_label, value = fields.get(rest, (rest, ""))
        problem = f'It calls the {prompt_label} normal, but that field documents: "{value}".'
    elif kind == "negated_finding_asserted":
        problem = f'It states "{rest.replace("_", " ")}" as present, but the note says it is absent.'
    elif kind == "unexpanded_abbreviation":
        problem = f'It contains the abbreviation "{rest}"; write the full clinical term.'
    else:
        problem = _FEEDBACK_SIMPLE.get(kind, f"It failed an automatic check ({reason}).")
    return (
        f"Your caption was rejected. {problem} Rewrite it following all of the original rules, "
        "keeping every other finding as written. Output only the corrected caption."
    )


def region_note_invalid_caption_reason(
    caption: str,
    max_chars: int,
    row: dict[str, str],
) -> str:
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
    for pattern in METADATA_LEAKAGE_PATTERNS:
        if re.search(pattern, lowered):
            return "metadata_leakage"
    for pattern in EXAM_METHOD_OUTPUT_PATTERNS:
        if re.search(pattern, lowered):
            return "exam_method_context"
    if len(caption.split()) < 3:
        return "too_short"

    leftover = _unexpanded_abbreviation(caption)
    if leftover:
        return f"unexpanded_abbreviation:{leftover}"

    fields = documented_region_note_fields(row)
    abnormal_fields = [
        key_label
        for _prompt_label, key_label, value in fields
        if not _region_note_field_is_normal(value)
    ]
    if abnormal_fields and _caption_is_all_normal(caption):
        return "all_normal_on_abnormal_source"

    values = {key_label: value for _prompt_label, key_label, value in fields}
    for key_label in abnormal_fields:
        if _field_normal_claim(caption, key_label) and not _caption_negates_field(caption, values[key_label]):
            return f"field_normal_on_abnormal_source:{key_label}"

    missing_normal = _missing_normal_field(caption, fields)
    if missing_normal:
        return f"missing_normal_field:{missing_normal}"

    missing_finding = _missing_source_finding(caption, fields)
    if missing_finding:
        return f"missing_source_finding:{missing_finding}"

    asserted = _negated_finding_asserted(caption, fields)
    if asserted:
        return f"negated_finding_asserted:{asserted}"

    return ""
