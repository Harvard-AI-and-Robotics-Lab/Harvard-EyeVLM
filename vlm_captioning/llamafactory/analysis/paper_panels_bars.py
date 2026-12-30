#!/usr/bin/env python3
"""Bar panels for the paper figures (b02 backbones, b03 regions, b04 adaptation, b05c subgroups). Aggregates only.
    python paper_panels_bars.py <paper_stats.json> <out_dir> [similarity_abn_stats.json]"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
R, PR, SG = S["runs"], S["pairs"], S["subgroups"]
SIM = json.load(open(sys.argv[3]))["runs"] if len(sys.argv) > 3 else json.load(open(Path(sys.argv[1]).parent / "similarity_abn_stats.json"))["runs"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"MedGemma 4B": "#3C5488", "MedGemma 1.5 4B": "#4DBBD5", "MedMO 4B": "#8491B4",
       "Gemma 3 4B": "#E64B35", "Qwen3-VL 4B": "#F39B7F", "Qwen3-VL 8B": "#B03A2E"}
MET = {"finding_f1": ("LLM-graded F1", "#3C5488"), "finding_precision": ("Precision", "#8491B4"), "finding_recall": ("Recall", "#00A087"),
       "sig_missed": ("Significant omission", "#7E6148"), "sig_invented": ("Significant unsupported", "#B09C85")}
# low-saturation palette for the main panels (b02, b04, b05c)
MUTED = {"MedGemma 4B": "#3B5B7A", "MedGemma 1.5 4B": "#6F8FAF", "MedMO 4B": "#A7BED3",
         "Gemma 3 4B": "#4F7C74", "Qwen3-VL 4B": "#7FA69E", "Qwen3-VL 8B": "#B5CEC8"}
M_MET = {"finding_precision": ("Precision", "#A7BED3"), "finding_recall": ("Recall", "#6F8FAF"), "finding_f1": ("LLM-graded F1", "#3B5B7A")}
M_TXT = (("ROUGE-L", "#5E6B78"), ("BLEU-4", "#BAC3CC"))
M_SIM = ("LLM-graded similarity", "#4F7C74")


def sim_rows(runs):
    """Bottom-panel series on a common 0-100 scale: LLM-graded similarity, ROUGE-L, BLEU-4."""
    return [(M_SIM[0], M_SIM[1], [SIM[r]["all"][0] for r in runs]),
            (M_TXT[0][0], M_TXT[0][1], [100 * R[r]["rouge_l"] for r in runs]),
            (M_TXT[1][0], M_TXT[1][1], [100 * R[r]["bleu_4"] for r in runs])]


def tint(h, f=0.55):
    h = h.lstrip("#"); r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % tuple(int(c + (255 - c) * f) for c in (r, g, b))


FT = ["MedGemma 4B", "MedGemma 1.5 4B", "MedMO 4B", "Gemma 3 4B", "Qwen3-VL 4B", "Qwen3-VL 8B"]
REG = ["optic disc", "macula", "retinal vessels", "peripheral retina"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.2, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                     "legend.fontsize": 6.6, "svg.fonttype": "none"})
index = []


def save(fig, name, desc):
    for e in ("png", "svg", "pdf"):
        fig.savefig(out / f"{name}.{e}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig); index.append((name, desc))


def bars(ax, labels, series, width=0.8, values=True, fmt="{:.2f}", fs=5.4, ci=False):
    """series: list of (legend label, colour, [value or [v, lo, hi], ...])."""
    n = len(series); w = width / n; x = np.arange(len(labels))
    for s, (lab, c, vals) in enumerate(series):
        xs = x - width / 2 + w * (s + 0.5)
        v = [a[0] if isinstance(a, list) else a for a in vals]
        ax.bar(xs, v, w * 0.92, color=c, label=lab, edgecolor="white", linewidth=0.4)
        if ci:
            ax.errorbar(xs, v, yerr=[[a[0] - a[1] for a in vals], [a[2] - a[0] for a in vals]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
        if values:
            for xi, vi in zip(xs, v):
                ax.text(xi, vi, fmt.format(vi), ha="center", va="bottom", fontsize=fs, color=INK2, rotation=90 if n >= 3 else 0)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def two_rows(labels, keys_top, keys_bot, title, name, desc, figsize=(7.0, 3.6), rot=0, colors=None):
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"hspace": 0.15, "height_ratios": [1.25, 1]})
    if colors:  # single metric, one colour per bar
        x = np.arange(len(labels)); v = [R[r][keys_top[0]][0] for _, r in labels]
        axs[0].bar(x, v, 0.6, color=colors, edgecolor="white", linewidth=0.4)
        for xi, vi in zip(x, v): axs[0].text(xi, vi, f"{vi:.3f}", ha="center", va="bottom", fontsize=6, color=INK2)
        axs[0].set_xticks(x); axs[0].grid(axis="y", color=GRID, lw=0.6); axs[0].set_axisbelow(True)
        axs[0].set_ylabel(MET[keys_top[0]][0]); axs[0].set_ylim(0, max(v) * 1.2)
    else:
        bars(axs[0], [l for l, _ in labels], [(MET[k][0], MET[k][1], [R[r][k][0] for _, r in labels]) for k in keys_top], values=True)
        axs[0].set_ylabel("Score"); axs[0].set_ylim(0, max(R[r][k][0] for _, r in labels for k in keys_top) * 1.45)
        axs[0].legend(ncol=3, loc="upper left")
    axs[0].set_title(title)
    bars(axs[1], [l for l, _ in labels], [(MET[k][0], MET[k][1], [100 * R[r][k][0] for _, r in labels]) for k in keys_bot], fmt="{:.0f}")
    axs[1].set_ylabel("% exams"); axs[1].set_ylim(0, 112); axs[1].legend(ncol=2, loc="upper right")
    plt.setp(axs[1].get_xticklabels(), rotation=rot, ha="right" if rot else "center")
    save(fig, name, desc)


# b02 fine-tuned backbones
# b02 fine-tuned backbones: LLM-graded F1 (top), ROUGE-L / BLEU-4 (bottom)
lab2 = [k.replace("MedGemma 1.5 4B", "MedGemma\n1.5 4B").replace(" 4B", "\n4B").replace("\n1.5\n4B", "\n1.5 4B").replace(" 8B", "\n8B") for k in FT]
fig, axs = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True, gridspec_kw={"hspace": 0.15, "height_ratios": [1.1, 1]})
x = np.arange(len(FT)); v = [R[k]["finding_f1"][0] for k in FT]
axs[0].bar(x, v, 0.6, color=[MUTED[k] for k in FT], edgecolor="white", linewidth=0.4)
for xi, vi in zip(x, v): axs[0].text(xi, vi, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
axs[0].set_ylabel("LLM-graded F1"); axs[0].set_ylim(0, 0.3); axs[0].grid(axis="y", color=GRID, lw=0.6); axs[0].set_axisbelow(True)
axs[0].set_title("Fine-tuned backbones")
bars(axs[1], lab2, sim_rows(FT), fmt="{:.1f}", fs=5.6)
axs[1].set_ylabel("Similarity (0–100)"); axs[1].set_ylim(0, 85); axs[1].legend(ncol=3, loc="upper left")
save(fig, "b02_backbones", "Six fine-tuned backbones: LLM-graded F1 (top) and LLM-graded similarity, ROUGE-L and BLEU-4 on a 0-100 scale (bottom).")

# b03 regions x models
fig, axs = plt.subplots(3, 1, figsize=(6.0, 5.4), sharex=True, gridspec_kw={"hspace": 0.3})
for ax, (key, lab) in zip(axs, (("f1", "LLM-graded F1"), ("precision", "Precision"), ("recall", "Recall"))):
    bars(ax, ["Optic disc", "Macula", "Retinal vessels", "Peripheral retina"], [(k, COL[k], [R[k][f"{r}|{key}"][0] for r in REG]) for k in FT], fs=5)
    ax.set_ylabel(lab); ax.set_ylim(0, 0.8 if key == "precision" else 0.48)
axs[0].legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=6, handlelength=1.2, columnspacing=0.8)
for ax, letter in ((axs[0], "A"), (axs[1], "B")):
    ax.text(-0.115, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
save(fig, "b03_regions", "Regional F1, precision and recall for six fine-tuned models, grouped by anatomical region.")

# b04 adaptation ladder (MedGemma): LLM-graded P/R/F1 (top), ROUGE-L / BLEU-4 (bottom)
steps = [("Zero-shot", "Zero-shot MedGemma 4B"), ("Few-shot\nrandom", "Few-shot random k5 MedGemma 4B"), ("Few-shot\nretrieved", "Few-shot retrieved k5 MedGemma 4B"),
         ("Nearest\nreport", "Retrieval nearest report"), ("FT:\nLM", "MedGemma 4B LM only"), ("FT:\nLM + vision", "MedGemma 4B LM + vision, no projector"),
         ("FT:\nLM + vision\n+ projector", "MedGemma 4B")]
fig, axs = plt.subplots(2, 1, figsize=(6.8, 4.0), sharex=True, gridspec_kw={"hspace": 0.16, "height_ratios": [1.2, 1]})
labs = [l for l, _ in steps]
bars(axs[0], labs, [(M_MET[k][0], M_MET[k][1], [R[r][k][0] for _, r in steps]) for k in ("finding_precision", "finding_recall", "finding_f1")])
axs[0].set_ylabel("LLM-graded score"); axs[0].set_ylim(0, 0.36); axs[0].legend(ncol=3, loc="upper left")
axs[0].set_title("From prompting to fine-tuning (MedGemma 4B)")
bars(axs[1], labs, sim_rows([r for _, r in steps]), fmt="{:.1f}")
axs[1].set_ylabel("Similarity (0–100)"); axs[1].set_ylim(0, 90); axs[1].legend(ncol=3, loc="upper left")
for ax in axs: ax.axvspan(3.5, 6.5, color="#F2F4F6", zorder=0)
axs[0].text(5, 0.335, "fine-tuning", ha="center", fontsize=6.5, color=INK2)
save(fig, "b04_adaptation", "MedGemma 4B across prompting, retrieval and fine-tuning (LM; LM + vision; LM + vision + projector): LLM-graded precision/recall/F1 (top) and LLM-graded similarity, ROUGE-L and BLEU-4 on a 0-100 scale (bottom).")

# b05 subgroups: 3 models without (solid) and with demographics (hatched)
order = [("sex=female", "Female"), ("sex=male", "Male"), ("age=<40", "<40 y"), ("age=40-59", "40–59 y"), ("age=60-74", "60–74 y"), ("age=75+", "≥75 y"),
         ("race=White", "White"), ("race=Black or African American", "Black"), ("race=Asian", "Asian"), ("race=Other", "Other race"),
         ("ethnicity=1.0", "Hispanic"), ("ethnicity=0.0", "Not Hispanic")]
ms3 = ["MedGemma 4B", "Gemma 3 4B", "Qwen3-VL 4B"]


def subgroup_panel(ax):
    x = np.arange(len(order)); w = 0.8 / 6
    for j, m in enumerate(ms3):
        a_ = [SG[m][g]["finding_f1"][0] for g, _ in order]; b_ = [SG[m + " +demo"][g]["finding_f1"][0] for g, _ in order]
        ax.bar(x - 0.4 + w * (2 * j + 0.5), a_, w * 0.92, color=MUTED[m], edgecolor="white", linewidth=0.3)
        ax.bar(x - 0.4 + w * (2 * j + 1.5), b_, w * 0.92, color=tint(MUTED[m]), edgecolor="white", linewidth=0.3)
    for b2 in (1.5, 5.5, 9.5): ax.axvline(b2, color=GRID, lw=0.8)
    for xc, lab in ((0.5, "Sex"), (3.5, "Age"), (7.5, "Race"), (10.5, "Ethnicity")):
        ax.text(xc, 0.315, lab, ha="center", fontsize=6.8, color=INK2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([o[1].replace("Not Hispanic", "Not\nHispanic").replace("Other race", "Other\nrace") for o in order], fontsize=6.4); ax.set_ylim(0.1, 0.32)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title("By subgroup")


sub_h = []
for m in ms3:
    sub_h += [plt.Rectangle((0, 0), 1, 1, color=MUTED[m], label=f"{m}, no demographics"),
              plt.Rectangle((0, 0), 1, 1, color=tint(MUTED[m]), label=f"{m}, with demographics")]
# subgroup panel, sized for the right-hand side of the composite Figure 3
with plt.rc_context({"font.size": 8.6}):
    fig, ax = plt.subplots(figsize=(4.7, 3.75)); subgroup_panel(ax); ax.set_ylabel("LLM-graded F1", fontsize=9); ax.set_title("")
    for t in ax.texts: t.set_fontsize(8.6)
    ax.set_xticklabels([t.get_text().replace("\n", " ") for t in ax.get_xticklabels()], fontsize=8.2, rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=8.2)
    ax.legend(handles=sub_h, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.8, handlelength=1.3, columnspacing=1.4, labelspacing=0.35)
    save(fig, "b05c_demographics_subgroups_tall", "LLM-graded F1 by sex, age, race and ethnicity for three models without and with demographic inputs.")
(out / "INDEX_bars.md").write_text("# Grouped-bar panels\n\n" + "\n".join(f"- **{n}** — {d}" for n, d in index) + "\n")
print(len(index), "bar panels")
