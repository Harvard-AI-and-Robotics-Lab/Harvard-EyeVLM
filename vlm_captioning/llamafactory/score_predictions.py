#!/usr/bin/env python3
"""Merge prediction shards, score every run with evaluate_captioning_metrics.py, and write one table.

    python vlm_captioning/llamafactory/score_predictions.py <data disk>/predictions/test_exam5000

Expects <dir>/<arm>/<model>.shard*.jsonl (run_predict_vllm.sh; arm finetuned_earlier holds the earlier
non-LLaMA-Factory runs) and optional <dir>/baseline_*.jsonl.
Writes <dir>/<arm>/<model>.jsonl, <model>.metrics.json and <dir>/summary.csv. Scores are also split
by the colour/grayscale tag in the --ids file.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = HERE.parent / "training" / "scripts" / "evaluate_captioning_metrics.py"
ALL_CSV = Path("/path/to/Clip_Fundus_224_Final/annotations/all.csv")
IDS = Path("/path/to/fundus_vlm/data/eval_subsets/test_exam5000.txt")
COLUMNS = ["bleu_1", "bleu_4", "rouge_l", "cider_d", "reference_term_overlap_f1",
           "clinical_concept_precision", "clinical_concept_recall", "clinical_concept_f1",
           "prediction_tokens_mean", "count"]


def score(pred: Path) -> dict:
    out = pred.with_suffix(".metrics.json")
    if not out.exists() or out.stat().st_mtime < pred.stat().st_mtime:
        subprocess.run([sys.executable, str(METRICS), "--predictions", str(pred), "--all-csv", str(ALL_CSV),
                        "--output", str(out)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred_dir", type=Path)
    ap.add_argument("--ids", type=Path, default=IDS)
    args = ap.parse_args()

    tag = dict(line.rstrip("\n").split("\t") for line in args.ids.open() if line.strip())
    runs: list[tuple[str, str, Path]] = []
    for base in sorted(p for p in args.pred_dir.glob("baseline_*.jsonl") if p.suffixes == [".jsonl"]):  # not the subset splits
        runs.append(("baseline", base.stem.removeprefix("baseline_"), base))
    for arm in sorted(d.name for d in args.pred_dir.iterdir() if d.is_dir()):  # zeroshot, finetuned, finetuned_vislora, ...
        models = sorted({p.name.split(".shard")[0] for p in (args.pred_dir / arm).glob("*.shard*.jsonl")})
        for model in models:
            merged = args.pred_dir / arm / f"{model}.jsonl"
            rows = [line for p in sorted((args.pred_dir / arm).glob(f"{model}.shard*.jsonl")) for line in p.open()]
            if len(rows) < len(tag):
                print(f"skip {arm}/{model}: {len(rows)}/{len(tag)} predictions so far")
                continue
            if not merged.exists() or merged.read_text() != "".join(rows):  # keep mtime so cached metrics stay valid
                merged.write_text("".join(rows))
            runs.append((arm, model, merged))

    table = []
    for arm, model, path in runs:
        rows = [json.loads(line) for line in path.open()]
        for subset in ("all", "colour", "grayscale"):
            part = path if subset == "all" else path.with_name(f"{path.stem}.{subset}.jsonl")
            if subset != "all":
                text = "".join(json.dumps(r) + "\n" for r in rows if tag.get(r["id"]) == subset)
                if not part.exists() or part.read_text() != text:
                    part.write_text(text)
            m = score(part)
            table.append({"arm": arm, "model": model, "subset": subset, **{c: m.get(c) for c in COLUMNS}})
            print(f"{arm:9s} {model:22s} {subset:9s} BLEU-4 {m['bleu_4']:.3f}  ROUGE-L {m['rouge_l']:.3f}  "
                  f"clinical F1 {m['clinical_concept_f1']:.3f}", flush=True)
    with (args.pred_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "model", "subset", *COLUMNS])
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    main()
