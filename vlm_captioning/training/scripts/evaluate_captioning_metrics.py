#!/usr/bin/env python3
"""Compute captioning metrics for generated fundus reports.

Input should be JSONL or JSON with one object per sample. Supported keys:

- prediction / pred / generated / output
- reference / target / label / ground_truth
- id optional

This script intentionally has no required ML dependencies. It computes
ROUGE-L, BLEU-1..4, exact match, length stats, and a simple fundus finding F1.
If `bert_score` is installed, pass `--bertscore` to add BERTScore F1.
If `--config` points to a YAML file with `metrics`, BERTScore is enabled
automatically when `bertscore_f1` is listed.

REFERENCE SEMANTICS (important for interpretation):
  - ROUGE-L / BLEU / exact_match / domain_term_f1 score the prediction against the
    HELD-OUT TRAINING CAPTION (the Llama-distilled `answer`/`reference`). They measure
    fluency/agreement with the distilled target — NOT clinical fidelity to the source note.
  - entity_f1 (with --all-csv) scores the prediction against the ORIGINAL SOURCE clinical
    note (documented findings). This is the clinical-correctness signal.
  Read overlap metrics and entity_f1 as complementary, not interchangeable.
All scalar comparative metrics also report a deterministic 95% bootstrap CI (`*_ci95_*`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable


PRED_KEYS = ("prediction", "pred", "generated", "generation", "output")
REF_KEYS = ("reference", "target", "label", "ground_truth", "answer")


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


def bootstrap_ci(stat_fn: Callable[[list[int]], float], n: int,
                 n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Deterministic 95% percentile-bootstrap CI for a statistic over sample indices.
    `stat_fn(indices)` recomputes the metric on a resample; returns (low, high)."""
    rng = random.Random(seed)
    vals = sorted(stat_fn([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot))
    m = len(vals)
    return (vals[int(0.025 * m)], vals[min(m - 1, int(0.975 * m))])

FINDING_TERMS = (
    "atrophy",
    "cotton-wool",
    "cws",
    "detachment",
    "drusen",
    "edema",
    "erm",
    "epiretinal membrane",
    "exudate",
    "fibrosis",
    "hemorrhage",
    "heme",
    "hyperemia",
    "laser",
    "lesion",
    "microaneurysm",
    "neovascularization",
    "normal",
    "pigment",
    "scar",
    "subretinal fluid",
    "tear",
    "traction",
    "white-without-pressure",
)

ANATOMY_TERMS = (
    "optic disc",
    "disc",
    "macula",
    "vessels",
    "retinal vessels",
    "peripheral retina",
    "periphery",
    "left eye",
    "right eye",
)


def normalize(text: str) -> str:
    text = text.lower()
    text = text.replace("dot-blot", "dot blot")
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


def load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "rows" in data:
        return data["rows"]
    if isinstance(data, dict) and any(key in data for key in PRED_KEYS):
        return [data]
    raise ValueError(
        f"{path} must be JSONL, a JSON list, a single prediction object, "
        "or a JSON object with rows"
    )


def first_key(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in row and row[key] is not None:
            return str(row[key])
    raise KeyError(f"Missing any of keys: {keys}")


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    pred_tokens = tokenize(pred)
    ref_tokens = tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_len(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(preds: list[str], refs: list[str], max_n: int) -> float:
    clipped = [0] * max_n
    totals = [0] * max_n
    pred_len = 0
    ref_len = 0

    for pred, ref in zip(preds, refs, strict=True):
        pred_tokens = tokenize(pred)
        ref_tokens = tokenize(ref)
        pred_len += len(pred_tokens)
        ref_len += len(ref_tokens)
        for n in range(1, max_n + 1):
            pred_counts = ngrams(pred_tokens, n)
            ref_counts = ngrams(ref_tokens, n)
            clipped[n - 1] += sum(
                min(count, ref_counts[gram]) for gram, count in pred_counts.items()
            )
            totals[n - 1] += max(len(pred_tokens) - n + 1, 0)

    if pred_len == 0:
        return 0.0
    precisions = [
        (clipped[i] + 1) / (totals[i] + 1) for i in range(max_n)
    ]
    brevity = 1.0 if pred_len > ref_len else math.exp(1 - ref_len / pred_len)
    return brevity * math.exp(sum(math.log(p) for p in precisions) / max_n)


def cider_d(preds: list[str], refs: list[str], n_max: int = 4, sigma: float = 6.0) -> float:
    """Corpus CIDEr-D (Vedantam et al., CVPR 2015), single reference per image — the near-universal
    captioning consensus metric. TF-IDF n-gram cosine (df over the reference set) with the CIDEr-D
    Gaussian length penalty + count clipping; scaled x10 as in the standard. Dep-free; reuses tokenize."""
    n_docs = len(refs)
    if n_docs == 0:
        return 0.0
    pred_tok = [tokenize(p) for p in preds]
    ref_tok = [tokenize(r) for r in refs]
    df: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(n_max)]
    for rt in ref_tok:
        for k in range(1, n_max + 1):
            for gram in set(ngrams(rt, k)):
                df[k - 1][gram] += 1
    log_n = math.log(max(1, n_docs))

    def vecs(tok: list[str]):
        vs, norms = [], []
        for k in range(1, n_max + 1):
            v: dict[tuple[str, ...], float] = {}
            for gram, c in ngrams(tok, k).items():
                v[gram] = c * (log_n - math.log(max(1.0, df[k - 1].get(gram, 0))))
            vs.append(v)
            norms.append(math.sqrt(sum(x * x for x in v.values())))
        return vs, norms

    total = 0.0
    for pt, rt in zip(pred_tok, ref_tok, strict=True):
        pv, pn = vecs(pt); rv, rn = vecs(rt)
        delta = len(pt) - len(rt)
        penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
        s = 0.0
        for k in range(n_max):
            if pn[k] == 0 or rn[k] == 0:
                continue
            sim = sum(min(pval, rv[k][g]) * rv[k][g] for g, pval in pv[k].items() if g in rv[k])
            s += (sim / (pn[k] * rn[k])) * penalty
        total += (s / n_max) * 10.0
    return total / n_docs


def meteor_corpus(preds: list[str], refs: list[str]) -> float | None:
    """Mean METEOR (synonym + stemming aware; better sentence-level human correlation than BLEU/ROUGE)
    via nltk. Returns None (caller records meteor_error) if nltk/WordNet is unavailable — never fatal."""
    try:
        from nltk.translate.meteor_score import meteor_score
    except Exception:
        return None
    def _score() -> float:
        if not refs:
            return 0.0
        return sum(meteor_score([tokenize(r)], tokenize(p))
                   for p, r in zip(preds, refs, strict=True)) / len(refs)
    try:
        return _score()
    except LookupError:  # WordNet corpus not present — try a one-time fetch, else give up gracefully
        try:
            import nltk
            nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
            return _score()
        except Exception:
            return None
    except Exception:
        return None


def term_set(text: str) -> set[str]:
    norm = normalize(text)
    terms = set()
    for term in FINDING_TERMS + ANATOMY_TERMS:
        if normalize(term) in norm:
            terms.add(term)
    return terms


def micro_f1(pred_sets: list[set[str]], ref_sets: list[set[str]]) -> dict[str, float]:
    tp = fp = fn = 0
    for pred, ref in zip(pred_sets, ref_sets, strict=True):
        tp += len(pred & ref)
        fp += len(pred - ref)
        fn += len(ref - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def infer_bertscore_num_layers(model_type: str) -> int | None:
    """Infer BERTScore num_layers for HF models outside bert-score's table."""
    try:
        from bert_score.utils import model2layers

        if model_type in model2layers:
            return None
    except Exception:
        pass

    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_type)
    except Exception:
        return None

    candidates = (config, getattr(config, "text_config", None), getattr(config, "encoder", None))
    for candidate in candidates:
        if candidate is None:
            continue
        for attr in ("num_hidden_layers", "n_layers", "num_layers", "encoder_layers"):
            value = getattr(candidate, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


def maybe_bertscore(
    preds: list[str],
    refs: list[str],
    model_type: str,
    num_layers: int | None = None,
    batch_size: int = 64,
) -> float | None:
    try:
        from bert_score import score
    except ImportError:
        return None

    num_layers = num_layers or infer_bertscore_num_layers(model_type)
    kwargs: dict[str, Any] = {
        "lang": "en",
        "model_type": model_type,
        "verbose": False,
        "batch_size": batch_size,
    }
    if num_layers is not None:
        kwargs["num_layers"] = num_layers

    try:
        _, _, f1 = score(preds, refs, **kwargs)
    except KeyError as exc:
        if str(exc).strip("'\"") == model_type:
            raise RuntimeError(
                f"BERTScore does not know the default layer count for {model_type}. "
                "The evaluator tried to infer it from the Hugging Face config but could not. "
                "Pass --bertscore-num-layers explicitly, for example 12 for BERT-base models."
            ) from exc
        raise
    return float(f1.mean().item())


def _stem(name: str) -> str:
    # Normalize the join key: drop any directory, strip the image extension, lowercase —
    # so prediction `id` and all.csv `image_name` join robustly across path/case variants.
    name = Path(str(name)).name
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name.lower()


def entity_metrics(rows: list[dict[str, Any]], all_csv: Path, image_name_column: str) -> dict[str, Any]:
    """Clinical entity F1 of each prediction against its SOURCE clinical note.

    Joins prediction `id` -> all.csv row by `image_name`, extracts documented
    findings from the note and findings asserted by the caption (shared regex
    extractors in `llm_prompting_notes`), and reports micro P/R/F1. Measures the
    VLM caption against ground-truth notes (not the distilled reference)."""
    import csv

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from llm_prompting_notes import extract_caption_entities, source_entities_for_row  # noqa: E402

    wanted: dict[str, bool] = {}
    for row in rows:
        rid = row.get("id")
        if rid is not None:
            wanted[_stem(rid)] = True

    src_ents: dict[str, set[str]] = {}
    with open(all_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or image_name_column not in reader.fieldnames:
            raise SystemExit(
                f"--all-csv has no '{image_name_column}' column "
                f"(columns: {(reader.fieldnames or [])[:8]}...)"
            )
        for r in reader:
            k = _stem(r.get(image_name_column, ""))
            if k in wanted and k not in src_ents:
                src_ents[k] = source_entities_for_row(r)

    tp = fp = fn = evaluated = unjoined = 0
    per_sample: list[tuple[int, int, int]] = []  # (tp, fp, fn) per joined row, for bootstrap CIs
    for row in rows:
        rid = row.get("id")
        if rid is None or _stem(rid) not in src_ents:
            unjoined += 1
            continue
        source = src_ents[_stem(rid)]
        pred = extract_caption_entities(first_key(row, PRED_KEYS))
        s_tp, s_fp, s_fn = len(pred & source), len(pred - source), len(source - pred)
        tp += s_tp; fp += s_fp; fn += s_fn
        per_sample.append((s_tp, s_fp, s_fn))
        evaluated += 1
    # M2: fail loud if the join silently lost a large fraction of rows.
    total = evaluated + unjoined
    if total and unjoined / total > 0.05:
        log(f"WARNING: entity-F1 join failed for {unjoined}/{total} ({unjoined/total:.1%}) "
            f"predictions — check id↔{image_name_column} formatting; entity_f1 is over the joined subset only.")

    def _f1_from(idx: list[int]) -> float:
        t = sum(per_sample[i][0] for i in idx); f = sum(per_sample[i][1] for i in idx); n_ = sum(per_sample[i][2] for i in idx)
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n_) if t + n_ else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        # clinical_concept_* = CheXbert/RadGraph-style clinical-concept F1 of the caption vs the SOURCE
        # note (the clinical-fidelity axis). (Old entity_* kept as back-compat aliases for one release.)
        "clinical_concept_precision": precision,
        "clinical_concept_recall": recall,
        "clinical_concept_f1": f1,
        "clinical_concept_evaluated_count": evaluated,
        "clinical_concept_unjoined_count": unjoined,
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "entity_evaluated_count": evaluated,
        "entity_unjoined_count": unjoined,
    }
    if evaluated >= 2:
        lo, hi = bootstrap_ci(_f1_from, evaluated)
        out["clinical_concept_f1_ci95_low"], out["clinical_concept_f1_ci95_high"] = lo, hi
        out["entity_f1_ci95_low"], out["entity_f1_ci95_high"] = lo, hi
    return out


def config_metrics(path: Path | None) -> list[str]:
    if path is None:
        return []
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Missing dependency: pyyaml is required when using --config.") from exc
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    metrics = config.get("metrics", [])
    if not isinstance(metrics, list):
        raise ValueError(f"{path} metrics field must be a list")
    return [str(metric) for metric in metrics]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Legacy YAML (escape hatch) for the metric list.")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="Overlap metrics to request; default rouge_l/bleu_4/domain_term_f1.")
    parser.add_argument("--bertscore", action="store_true")
    parser.add_argument("--bertscore-model", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract")
    parser.add_argument("--bertscore-num-layers", type=int, default=None)
    parser.add_argument("--bertscore-batch-size", type=int, default=64)
    parser.add_argument(
        "--all-csv",
        type=Path,
        default=None,
        help="all.csv with source notes; enables clinical entity F1 (join by image_name).",
    )
    parser.add_argument("--image-name-column", default="image_name")
    return parser.parse_args()


def evaluate_predictions(args: argparse.Namespace) -> dict[str, Any]:
    # Metric list: explicit --metrics > legacy --config's `metrics` > default (the list every
    # config used). Note ROUGE/BLEU/domain-F1/entity-F1 are computed regardless; this list only
    # records what was requested + toggles optional bertscore.
    requested_metrics = (getattr(args, "metrics", None)
                         or config_metrics(getattr(args, "config", None))
                         or ["rouge_l", "bleu_4", "cider_d", "meteor", "reference_term_overlap_f1"])
    if "bertscore_f1" in requested_metrics:
        args.bertscore = True

    rows = load_rows(args.predictions)
    preds = [first_key(row, PRED_KEYS) for row in rows]
    refs = [first_key(row, REF_KEYS) for row in rows]
    # M6: an OOM during generation emits the "[OOM]" sentinel. Count + flag it (it is scored as a
    # failed caption, NOT filtered — filtering would change the row count and break the
    # identical-subset guarantee across models).
    oom_count = sum(1 for p in preds if p.strip() == "[OOM]")
    if oom_count:
        log(f"WARNING: {oom_count}/{len(rows)} predictions are '[OOM]' sentinels (generation OOM); "
            f"scored as failed captions, not filtered.")

    pred_terms = [term_set(pred) for pred in preds]
    ref_terms = [term_set(ref) for ref in refs]
    domain = micro_f1(pred_terms, ref_terms)
    n_rows = len(rows)
    per_rouge = [rouge_l(p, r) for p, r in zip(preds, refs, strict=True)]

    metrics: dict[str, Any] = {
        "count": n_rows,
        "oom_sentinel_count": oom_count,
        "requested_metrics": requested_metrics,
        # --- BLOCK 1: NLG overlap vs the (Llama-distilled) reference caption (headline) ---
        "rouge_l": (sum(per_rouge) / n_rows) if rows else 0.0,
        "bleu_4": corpus_bleu(preds, refs, 4) if rows else 0.0,
        "cider_d": cider_d(preds, refs) if rows else 0.0,
        # appendix overlap (low standalone signal; kept for completeness):
        "bleu_1": corpus_bleu(preds, refs, 1) if rows else 0.0,
        "bleu_2": corpus_bleu(preds, refs, 2) if rows else 0.0,
        "bleu_3": corpus_bleu(preds, refs, 3) if rows else 0.0,
        "prediction_tokens_mean": sum(len(tokenize(p)) for p in preds) / len(rows) if rows else 0.0,
        "reference_tokens_mean": sum(len(tokenize(r)) for r in refs) / len(rows) if rows else 0.0,
        # reference_term_overlap_* = lexical clinical-term overlap vs the REFERENCE caption (regex),
        # i.e. an OVERLAP metric, NOT clinical fidelity (that is clinical_concept_* vs the source note).
        "reference_term_overlap_precision": domain["precision"],
        "reference_term_overlap_recall": domain["recall"],
        "reference_term_overlap_f1": domain["f1"],
        "domain_term_precision": domain["precision"],   # back-compat alias (one release)
        "domain_term_recall": domain["recall"],
        "domain_term_f1": domain["f1"],
    }
    meteor_val = meteor_corpus(preds, refs) if rows else 0.0
    metrics["meteor"] = meteor_val
    if meteor_val is None:
        metrics["meteor_error"] = "nltk/WordNet unavailable — `pip install nltk` + WordNet corpus to enable METEOR."

    # H1: deterministic 95% bootstrap CIs for the key comparative overlap metrics, so a
    # condition/model difference can be judged against its uncertainty (not just a point).
    if n_rows >= 2:
        rl = bootstrap_ci(lambda idx: sum(per_rouge[i] for i in idx) / len(idx), n_rows)
        df = bootstrap_ci(lambda idx: micro_f1([pred_terms[i] for i in idx],
                                               [ref_terms[i] for i in idx])["f1"], n_rows)
        metrics["rouge_l_ci95_low"], metrics["rouge_l_ci95_high"] = rl
        metrics["reference_term_overlap_f1_ci95_low"], metrics["reference_term_overlap_f1_ci95_high"] = df
        metrics["domain_term_f1_ci95_low"], metrics["domain_term_f1_ci95_high"] = df  # back-compat alias

    if getattr(args, "all_csv", None):
        try:
            metrics.update(entity_metrics(rows, args.all_csv, getattr(args, "image_name_column", "image_name")))
        except Exception as exc:  # pragma: no cover - depends on all.csv availability
            metrics["entity_f1_error"] = str(exc)

    if args.bertscore:
        try:
            metrics["bertscore_f1"] = maybe_bertscore(
                preds,
                refs,
                args.bertscore_model,
                getattr(args, "bertscore_num_layers", None),
                getattr(args, "bertscore_batch_size", 64),
            )
            if metrics["bertscore_f1"] is None:
                metrics["bertscore_f1_error"] = "Install bert-score to compute this metric."
        except Exception as exc:  # pragma: no cover - depends on optional HF assets
            metrics["bertscore_f1"] = None
            metrics["bertscore_f1_error"] = str(exc)

    output = json.dumps(metrics, indent=2, sort_keys=True)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    evaluate_predictions(parse_args())


if __name__ == "__main__":
    main()
