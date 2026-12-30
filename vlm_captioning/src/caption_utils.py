#!/usr/bin/env python3
"""Shared utilities for fundus caption construction."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path


MISSING = {"", "nan", "none", "null", "na", "n/a"}
PATHOLOGY_HINTS = (
    "detachment",
    "hemorr",
    "haemorr",
    "exud",
    "edema",
    "oedema",
    "tear",
    "hole",
    "break",
    "lattice",
    "scar",
    "fibros",
    "drusen",
    "atroph",
    "neov",
    "cyst",
    "traction",
    "laser",
)

ABBREVIATIONS = {
    r"\berm\b": "epiretinal membrane",
    r"\bdbh\b": "dot-blot hemorrhages",
    r"\bpvr\b": "proliferative vitreoretinopathy",
    r"\brpe\b": "retinal pigment epithelium",
    r"\bnve\b": "neovascularization elsewhere",
    r"\bma\b": "microaneurysms",
    r"\bped\b": "pigment epithelial detachment",
    r"\birf\b": "intraretinal fluid",
    r"\bsrf\b": "subretinal fluid",
    r"\bnvd\b": "neovascularization of the disc",
    r"\bnv\b": "neovascularization",
    r"\bma(s)?\b": "microaneurysms",
    r"\birh\b": "intraretinal hemorrhages",
    r"\bwwp\b": "white-without-pressure",
    r"\bppa\b": "peripapillary atrophy",
    r"\bchrpe\b": "congenital hypertrophy of the retinal pigment epithelium",
    r"\bcrs\b": "chorioretinal scarring",
    r"\bprp\b": "panretinal photocoagulation",
    r"\bsrh\b": "subretinal hemorrhage",
    r"\bmod\b": "moderately",
    r"\bheme\b": "hemorrhage",
    r"\besp\b": "especially",
    r"\bsb\b": "scleral buckle",
    r"\binftemp\b": "inferotemporal",
    r"\bsuptemp\b": "superotemporal",
    r"\binfeiror\b": "inferior",
    r"\bdbh(s)?\b": "dot-blot hemorrhages",
    r"\bcws\b": "cotton-wool spots",
    r"\bcme\b": "cystoid macular edema",
    r"\birma\b": "intraretinal microvascular abnormalities",
    r"\bwwop\b": "white without pressure",
    r"\bcnvm\b": "choroidal neovascular membrane",
    r"\btrd\b": "tractional retinal detachment",
    r"\brrd\b": "rhegmatogenous retinal detachment",
    r"\bbrvo\b": "branch retinal vein occlusion",
    r"\bcrvo\b": "central retinal vein occlusion",
    r"\bbrao\b": "branch retinal artery occlusion",
    r"\bnvi\b": "neovascularization of the iris",
    r"\bftmh\b": "full-thickness macular hole",
    r"\bpvd\b": "posterior vitreous detachment",
    r"\bvmt\b": "vitreomacular traction",
    r"\bcsme\b": "clinically significant macular edema",
    r"\brnfl\b": "retinal nerve fiber layer",
    r"\bonh\b": "optic nerve head",
    r"\bga\b": "geographic atrophy",
    r"\bnrr\b": "neuroretinal rim",
    r"\bsta\b": "superotemporal arcade",
    r"\bita\b": "inferotemporal arcade",
    r"\bsn\b": "superonasal",
    r"\bst\b": "superotemporal",
    r"\bdfe\b": "dilated fundus examination",
    r"\bsde\b": "scleral depressed examination",
    r"\bncs\b": "nuclear cataract sclerosis",
    r"\bprh\b": "preretinal hemorrhage",
    r"\bvh\b": "vitreous hemorrhage",
    r"\bcr\b": "chorioretinal",
    r"\brd\b": "retinal detachment",
    r"\bav\b": "arteriovenous",
    r"\bcr scar(s)?\b": "chorioretinal scars",
    r"\bcra\b": "chorioretinal atrophy",
    r"\bhst(s)?\b": "horseshoe tears",
    r"\bhyperpig\b": "hyperpigmentation",
    r"\bit\b": "inferotemporal",
    r"\bsup\b": "superior",
    r"\binf\b": "inferior",
    r"\btemp\b": "temporal",
    r"\bnasal\b": "nasal",
}

NOISE_PATTERNS = [
    r"\bDFE\b[^,.;]*",
    r"\bOU\b[^,.;]*",
    r"\bOD\b[^,.;]*",
    r"\bOS\b[^,.;]*",
    r"\bdilated fundus examination\b(?:\s+\d{1,2}/\d{1,2}/\d{2,4})?\s*:?\s*",
    r"\b360(?:-degree)?\s+scleral depressed examination\b",
    r"\bscleral depressed examination\b",
    r"\bvs\.?\s+prior exam\b",
    r"\boriginally\s+\d+[^,.;]*",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    r"\?+",
    r"\s{2,}",
]

EDUCATION_LEVEL_TEXT = {
    "8th Grade or Less": "8th grade or less",
    "Some High School": "some high school",
    "Graduated - High School": "high school",
    "Obtained GED": "GED",
    "Some College": "some college",
    "Graduated - College": "college",
    "Associate's; vocational; or technical degree": "an associate's, vocational, or technical degree",
    "Graduated - Grad School": "graduate school",
    "Graduated - Post Graduate": "postgraduate",
    "Did not attend school": "no formal schooling",
    "Other": "other",
}
MARITAL_STATUS_TEXT = {
    "Married/CU": "married or in a civil union",
    "Single": "single",
    "Widowed": "widowed",
    "Divorced": "divorced",
    "Legally Sepa": "legally separated",
    "Life Partner": "with a life partner",
}

DEVICE_VIEW_ANGLE_COLS = ["DICOM_ViewingAngle", "HRM_ViewAngle"]
MAX_VIEW_ANGLE_DEGREES = 220.0
# Race values that don't carry informative descriptive content as adjectives.
RACE_SKIP_VALUES = {"", "other", "two or more"}
UNKNOWN_METADATA_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "unavailable",
    "unknown",
    "prefer not to say/decline",
    "patient doesn't know",
}
DECLINED_METADATA_VALUES = {"declined", "prefer not to say/decline"}
LATERALITY_COL = "eye_match_type"
KEY_COL = "image_path"
DEFAULT_PATIENT_COLUMN = "mrn_new"
DEFAULT_SEED = 42
OPENER_STYLES = ("fixed", "varied")

# Canonical metadata-mode definitions. Single source of truth for both the
# builder (`build_captioning_dataset.py`) and the prompt-context constructor
# (`caption_text.py`). Alias keys (e.g. `demographic`, `both`) are permanent.
METADATA_DIRS = {
    "neither":                       "no_metadata",
    "demographic":                   "demographics",                  # permanent alias
    "demographics":                  "demographics",
    "device":                        "device",
    "both":                          "demographics_device",           # permanent alias
    "demographics_device":           "demographics_device",
    "demographic_extended":          "demographics_extended",         # permanent alias
    "demographics_extended":         "demographics_extended",
    "both_extended":                 "demographics_extended_device",  # permanent alias
    "demographics_extended_device":  "demographics_extended_device",
}
METADATA_MODES = frozenset(METADATA_DIRS)
DEMOGRAPHIC_MODES = frozenset(k for k, v in METADATA_DIRS.items() if "demographics" in v)
EXTENDED_DEMOGRAPHIC_MODES = frozenset(k for k, v in METADATA_DIRS.items() if "extended" in v)
DEVICE_MODES = frozenset(k for k, v in METADATA_DIRS.items() if "device" in v)


def _clean(text: str) -> str:
    x = str(text).strip()
    x = re.sub(r"\s+", " ", x)
    x = x.replace(";", ",")
    x = x.replace("..", ".")
    x = x.replace("degenration", "degeneration")
    x = x.replace("Degenration", "Degeneration")
    x = re.sub(r"\bchorodal\b", "choroidal", x, flags=re.IGNORECASE)
    return x.strip(" ,.;:")


def _expand_abbreviations(text: str) -> str:
    t = text
    for pat, repl in ABBREVIATIONS.items():
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    return t


def _remove_noise(text: str) -> str:
    t = text
    for pat in NOISE_PATTERNS:
        t = re.sub(pat, " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\b(?:on|by|with)\s*$", " ", t, flags=re.IGNORECASE)
    return t.strip(" ,.;")


def _sentence_case(text: str) -> str:
    t = _clean(text)
    if not t:
        return t
    return t[0].upper() + t[1:]


def _polish_value(text: str) -> str:
    t = _clean(text)
    t = _expand_abbreviations(t)
    t = _remove_noise(t)
    t = _clean(t)
    return _sentence_case(t)


def _truncate_sentence(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 1]
    punct = max(cut.rfind(". "), cut.rfind("; "), cut.rfind(", "))
    if punct > 40:
        cut = cut[: punct + 1]
    else:
        space = cut.rfind(" ")
        if space > 40:
            cut = cut[:space]
    return cut.rstrip(" ,.;") + "."


def _ensure_terminal_punctuation(text: str) -> str:
    t = _clean(text)
    if not t:
        return t
    if t[-1] in ".!?":
        return t
    return t + "."


def _normalize_finding_text(text: str) -> str:
    t = _clean(text)
    t = re.sub(r"\s*/\s*", " and ", t)
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" ,.;")
    return _sentence_case(t)


def _is_missing(text: str) -> bool:
    return _clean(text).lower() in MISSING


def _is_unknown_metadata(text: str) -> bool:
    return _clean(text).lower() in UNKNOWN_METADATA_VALUES


def _likely_pathology(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in PATHOLOGY_HINTS)


def _is_normal_text(text: str) -> bool:
    t = _clean(text).lower()
    if t in MISSING:
        return False
    normalized = re.sub(r"\s+", " ", t.replace(".", "")).strip(" ,;")
    normal_patterns = (
        r"normal",
        r"(?:hazy view )?grossly normal",
        r"unremarkable",
        r"within normal limits",
        r"wnl",
        r"(?:retina )?attached(?: 360)?",
        r"(?:retina )?flat(?: 360)?",
        r"(?:retina )?flat and attached(?: 360)?",
        r"(?:retina )?attached and flat(?: 360)?",
        r"no (?:significant )?(?:abnormalit(?:y|ies)|lesions?|breaks?|tears?|holes?|detachment|edema|fluid|hemorrhages?|heme|neovascularization)(?: (?:seen|noted|observed|identified|detected|documented))?",
    )

    # A clause that negates a finding ("no neovascularization of the disc",
    # "no edema or pallor", "without hemorrhage") is clinically reassuring, i.e.
    # normal-compatible. Clinicians frequently write fields like
    # "Normal, no neovascularization" — the rigid finding-list pattern above
    # only matches a fixed set of nouns, so handle the general negation here.
    # Excludes "...view..." so ungradeable notes ("no view") are not called normal.
    negation_prefixes = ("no ", "without ", "w/o ", "negative for ", "free of ", "absent ")

    def _matches_normal_clause(clause: str) -> bool:
        clause = clause.strip(" ,;")
        if not clause:
            return True
        if clause.startswith(negation_prefixes) and "view" not in clause:
            return True
        return any(re.fullmatch(pattern, clause) for pattern in normal_patterns)

    if _matches_normal_clause(normalized):
        return True
    clauses = [clause for clause in re.split(r"[,;]", normalized) if clause.strip()]
    if clauses and all(_matches_normal_clause(clause) for clause in clauses):
        return True
    if _likely_pathology(normalized):
        return False
    return False


def _split_eye(row: dict[str, str]) -> tuple[str, str]:
    eye_match = _clean(row.get(LATERALITY_COL, "")).lower()
    if "od" in eye_match:
        return "od", "right eye"
    if "os" in eye_match:
        return "os", "left eye"
    return "od", "eye"


def _field(row: dict[str, str], key: str) -> str:
    return _clean(row.get(key, ""))


def _first_nonempty(row: dict[str, str], keys: list[str]) -> str:
    for key in keys:
        val = _field(row, key)
        if not _is_missing(val):
            return val
    return ""


def _sex_word(row: dict[str, str]) -> str | None:
    detailed = _field(row, "SexDetailed").lower()
    if detailed in ("male", "m"):
        return "male"
    if detailed in ("female", "f"):
        return "female"

    v = _field(row, "male").lower()
    if v in ("1", "1.0", "true", "yes"):
        return "male"
    if v in ("0", "0.0", "false", "no"):
        return "female"
    return None


def _ethnicity_status(row: dict[str, str]) -> str:
    v = _field(row, "hispanic").lower()
    if v in ("1", "1.0", "true", "yes"):
        return "hispanic"
    if v in ("0", "0.0", "false", "no"):
        return "non_hispanic"

    detailed = _field(row, "EthnicGroupDetailed").lower()
    if detailed in ("hispanic", "hispanic or latino"):
        return "hispanic"
    if detailed in ("not hispanic", "not hispanic or latino"):
        return "non_hispanic"
    return "unknown"


def _race_word(row: dict[str, str]) -> str | None:
    raw = _field(row, "race").strip()
    lowered = raw.lower()
    if _is_unknown_metadata(raw) or lowered in DECLINED_METADATA_VALUES or lowered in RACE_SKIP_VALUES:
        return None
    return raw  # Verbatim: "White", "Black or African American", "Asian", etc.


def _compute_age(dob: str, date: str) -> int | None:
    """Age in full years from ISO dates (all.csv uses YYYY-MM-DD)."""
    dob = _clean(dob)
    date = _clean(date)
    if not dob or not date:
        return None
    m_dob = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", dob)
    m_dt = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", date)
    if not (m_dob and m_dt):
        return None
    try:
        y_dob, mo_dob, d_dob = (int(g) for g in m_dob.groups())
        y_dt, mo_dt, d_dt = (int(g) for g in m_dt.groups())
    except ValueError:
        return None
    age = y_dt - y_dob - (1 if (mo_dt, d_dt) < (mo_dob, d_dob) else 0)
    if age < 0 or age > 120:
        return None
    return age


def _education_level_text(row: dict[str, str], include_unknown: bool) -> str | None:
    v = _field(row, "HighestEducationLevel")
    lowered = v.lower()
    if _is_unknown_metadata(v):
        return "unknown" if include_unknown else None
    if lowered in DECLINED_METADATA_VALUES:
        return "unknown or declined" if include_unknown else None
    if v in EDUCATION_LEVEL_TEXT:
        return EDUCATION_LEVEL_TEXT[v]
    return v.lower() if v else ("unknown" if include_unknown else None)


def _marital_status_text(row: dict[str, str]) -> str:
    v = _field(row, "MaritalStatus")
    lowered = v.lower()
    if _is_unknown_metadata(v) or lowered in DECLINED_METADATA_VALUES:
        return "unknown"
    if v in MARITAL_STATUS_TEXT:
        return MARITAL_STATUS_TEXT[v]
    return v.lower()


def _language_text(row: dict[str, str]) -> str:
    v = _field(row, "language")
    if _is_unknown_metadata(v) or v.lower() in DECLINED_METADATA_VALUES:
        return "unknown"
    return v


def _country_of_origin_text(row: dict[str, str]) -> str | None:
    v = _field(row, "CountryOfOrigin")
    lowered = v.lower()
    if _is_unknown_metadata(v) or lowered in DECLINED_METADATA_VALUES:
        return None
    return v


def _format_view_angle(raw: str) -> str | None:
    v = _clean(raw)
    if _is_missing(v):
        return None
    try:
        deg = float(v)
    except ValueError:
        return None
    if deg <= 0 or deg > MAX_VIEW_ANGLE_DEGREES:
        return None
    if abs(deg - round(deg)) < 0.01:
        return f"{int(round(deg))}° field of view"
    return f"{deg:g}° field of view"


def _device_metadata_value(row: dict[str, str], key: str) -> str:
    value = _clean(_field(row, key)).replace("_", " ")
    value = re.sub(r"\s+", " ", value).strip()
    if _is_missing(value):
        return ""
    lowered = value.lower()
    if lowered in {"import", "import fundus camera"}:
        return ""
    return value


def _device_phrase(row: dict[str, str]) -> str:
    manufacturer = _device_metadata_value(row, "HRM_Manufacturer")
    device = _device_metadata_value(row, "HRM_DeviceDisplayName")
    model = _device_metadata_value(row, "HRM_ModelDescription")

    angle = _format_view_angle(_first_nonempty(row, DEVICE_VIEW_ANGLE_COLS))

    if not any((manufacturer, device, model, angle)):
        return ""

    if device:
        phrase = f"acquired using the {device} device"
        if manufacturer:
            phrase += f" from {manufacturer}"
        if model and model.lower() != device.lower():
            phrase += f", model {model}"
        if angle:
            phrase += f", with a {angle}"
        return phrase

    tokens: list[str] = []
    if manufacturer:
        tokens.append(f"from {manufacturer}")
    if model:
        tokens.append(f"model {model}")
    if angle:
        tokens.append(f"with a {angle}")
    return "acquired " + ", ".join(tokens)


def _article_for(phrase: str) -> str:
    if not phrase:
        return "a"
    first = phrase[0].lower()
    if first in "aeiou":
        return "an"
    if phrase.startswith(("8", "11", "18")):
        return "an"
    return "a"


def _join_clauses(clauses: list[str]) -> str:
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", and {clauses[-1]}"


def _base_demographic_sentence(row: dict[str, str]) -> str:
    age = _compute_age(row.get("dob", ""), row.get("date", ""))
    race = _race_word(row)
    ethnicity = _ethnicity_status(row)
    sex = _sex_word(row)

    clauses: list[str] = []
    if race:
        clauses.append(f"identifies as {race}")
    else:
        clauses.append("is of unknown race")

    if ethnicity == "hispanic":
        clauses.append("is of Hispanic descent")
    elif ethnicity == "non_hispanic":
        clauses.append("is of non-Hispanic ethnicity")
    else:
        clauses.append("has unknown ethnicity")

    if sex:
        clauses.append(f"identifies as {sex}")
    else:
        clauses.append("has unknown sex")

    lead = f"The patient, aged {age}, " if age is not None else "The patient "
    return lead + _join_clauses(clauses) + "."


def _demographic_phrase(row: dict[str, str]) -> str:
    """Natural patient demographics sentence for the standard demographics mode."""
    return _base_demographic_sentence(row)


def _extended_demographic_phrase(row: dict[str, str]) -> str:
    sentences = [_base_demographic_sentence(row)]

    sentences.append(f"Their primary language is {_language_text(row)}.")

    country = _country_of_origin_text(row)
    if country:
        sentences.append(f"They are originally from {country}.")
    else:
        sentences.append("Their country of origin is unknown.")

    education = _education_level_text(row, include_unknown=True) or "unknown"
    sentences.append(f"Their highest education level is {education}.")

    marital_status = _marital_status_text(row)
    if marital_status == "unknown":
        sentences.append("Their marital status is unknown.")
    else:
        sentences.append(f"They are currently {marital_status}.")
    return " ".join(sentences)


def _stable_index(key: str, modulo: int) -> int:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulo


def _stable_choice(options: tuple[str, ...], key: str, salt: str) -> str:
    return options[_stable_index(f"{salt}:{key}", len(options))]


def _caption_key(row: dict[str, str]) -> str:
    image_path = _clean(row.get(KEY_COL, ""))
    image_name = _clean(row.get("image_name", ""))
    return image_name or image_path


def load_keep_paths(path: Path) -> set[str]:
    keep: set[str] = set()
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"--keep-paths CSV is empty: {path}")
        col = "image_path" if "image_path" in reader.fieldnames else reader.fieldnames[0]
        for row in reader:
            v = (row.get(col) or "").strip()
            if v:
                keep.add(v)
    return keep
