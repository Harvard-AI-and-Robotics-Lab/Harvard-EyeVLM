#!/usr/bin/env python3
"""Editable schematic of zero-shot prompting, few-shot prompting and fine-tuning (one PowerPoint slide of native
shapes), plus a matplotlib preview drawn from the same element list.
    PYTHONPATH=<python-pptx> python schematic_adaptation.py <out_dir>"""
import sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
W, H = 13.333, 7.5
INK, INK2, GREY_L, GREY = "1F1F1F", "52514E", "E9E8E4", "9A9993"
BLUE, BLUE_L = "2A78D6", "EEF4FC"
ORANGE, ORANGE_L = "EB6834", "FCE3D6"
FUNDUS, DISC = "C8553D", "F2C27A"
E = []  # element list shared by both renderers


def box(x, y, w, h, fill=None, line=None, text="", size=10, bold=False, color=INK, align="ctr", round_=True, lw=1.0, valign="mid", italic=False):
    E.append(dict(k="box", x=x, y=y, w=w, h=h, fill=fill, line=line, text=text, size=size, bold=bold, color=color,
                  align=align, round=round_, lw=lw, valign=valign, italic=italic))


def text(x, y, w, h, t, size=10, bold=False, color=INK, align="l", italic=False):
    box(x, y, w, h, text=t, size=size, bold=bold, color=color, align=align, round_=False, valign="top", italic=italic)


def circle(x, y, d, fill, line=None):
    E.append(dict(k="oval", x=x, y=y, w=d, h=d, fill=fill, line=line))


def fundus(x, y, d):
    circle(x, y, d, FUNDUS)
    circle(x + d * 0.58, y + d * 0.36, d * 0.24, DISC)


def arrow(x, y0, y1):
    E.append(dict(k="arrow", x=x, y0=y0, y1=y1))


def harrow(x0, x1, y):
    E.append(dict(k="harrow", x0=x0, x1=x1, y=y))


cols = [(0.35, "A", "Zero-shot prompting", "No task-specific examples or training"),
        (4.75, "B", "Few-shot prompting", "Five image–report examples placed in the prompt"),
        (9.15, "C", "Fine-tuning", "Model weights adapted on image–report pairs")]
CW = 3.85
status = {"A": [("frozen", GREY_L, GREY)] * 3, "B": [("frozen", GREY_L, GREY)] * 3,
          "C": [("LoRA", ORANGE_L, ORANGE), ("trained*", ORANGE, ORANGE), ("LoRA", ORANGE_L, ORANGE)]}
reports = {"A": "“Normal fundus. No abnormality is seen.”\nMostly normal reports;\nabnormal findings rarely stated",
           "B": "“Moderate NPDR with dot-blot haemorrhages …”\nReports abnormalities,\noften unsupported by the note",
           "C": "“Optic disc: cup-to-disc 0.6. Macula: drusen …”\nRegion-by-region report\nin the style of the notes"}
for x, L, title, sub in cols:
    text(x, 0.25, CW, 0.45, f"{L}   {title}", size=17, bold=True)
    text(x, 0.72, CW, 0.35, sub, size=11, color=INK2)
    # ---- inputs
    if L == "A":
        fundus(x + 0.15, 1.35, 1.05)
        box(x + 1.45, 1.35, CW - 1.5, 1.05, fill="FFFFFF", line=GREY, align="l", size=10, italic=True,
            text="“Fundus image of the\nleft eye. Create a\ncomprehensive report …”")
        text(x + 0.05, 2.5, CW, 0.3, "Input: test image + instruction", size=10, color=INK2)
    elif L == "B":
        for i in range(5):
            cx = x + 0.05 + i * 0.77
            box(cx, 1.2, 0.7, 0.95, fill="FFFFFF", line=GREY, round_=True)
            fundus(cx + 0.17, 1.27, 0.36)
            for j in range(3):
                box(cx + 0.1, 1.72 + j * 0.12, 0.5 - (0.12 if j == 2 else 0), 0.05, fill=GREY, round_=False, lw=0)
        text(x + 0.05, 2.2, CW, 0.3, "Examples: random, or most similar to the test image (DINOv2)", size=9.5, color=INK2)
        fundus(x + 0.1, 2.52, 0.38)
        text(x + 0.55, 2.55, CW - 0.6, 0.35, "+ test image + instruction", size=10, color=INK2)
    else:
        for i in (2, 1, 0):
            box(x + 0.15 + i * 0.09, 1.25 + i * 0.09, 1.6, 1.0, fill="FFFFFF", line=ORANGE, round_=True)
        fundus(x + 0.28, 1.4, 0.48)
        text(x + 0.82, 1.38, 0.95, 0.75, "image +\nreport\npairs", size=9.5, color=INK2)
        text(x + 2.05, 1.25, CW - 2.05, 1.0, "Training set\n633,648 images\n55,915 patients\n1 epoch", size=10.5, color=INK)
        text(x + 0.05, 2.5, CW, 0.3, "Inference: test image + instruction", size=10, color=INK2)
    arrow(x + CW / 2, 2.88, 3.28)
    # ---- model
    box(x, 3.3, CW, 1.85, fill=BLUE_L, line=BLUE, lw=1.25)
    text(x + 0.12, 3.36, CW, 0.32, "Vision–language model", size=11, bold=True, color=BLUE)
    names = ["Vision\nencoder", "Projector", "Language\nmodel"]
    bw, gap = 1.0, 0.3
    for i, (nm, (st, fill, edge)) in enumerate(zip(names, status[L])):
        bx = x + 0.17 + i * (bw + gap)
        box(bx, 3.78, bw, 0.85, fill=fill, line=edge, text=nm, size=10.5, bold=True, color="FFFFFF" if fill == ORANGE else INK)
        text(bx, 4.68, bw, 0.3, st, size=9.5, color=INK2, align="ctr", italic=True)
        if i < 2:
            harrow(bx + bw + 0.03, bx + bw + gap - 0.03, 4.2)
    arrow(x + CW / 2, 5.18, 5.55)
    # ---- output
    box(x, 5.6, CW, 1.0, fill="FFFFFF", line=INK2, align="l", size=10, valign="top",
        text="Generated report\n" + reports[L])
# legend
lx = 0.35
for lab, fill, edge in (("Frozen", GREY_L, GREY), ("LoRA adapters trained", ORANGE_L, ORANGE), ("Fully trained", ORANGE, ORANGE)):
    box(lx, 6.9, 0.3, 0.22, fill=fill, line=edge, round_=False)
    text(lx + 0.38, 6.87, 2.2, 0.3, lab, size=10, color=INK2)
    lx += 2.45
text(7.9, 6.88, 5.1, 0.5, "*Full for Gemma 3 and MedGemma; LoRA on the merger for Qwen3-VL and MedMO.\nExample reports are illustrative, not model outputs.", size=9, color=GREY, italic=True, align="r")


# ---------------- PowerPoint
def build_pptx(path):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.oxml.ns import qn
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rgb = lambda h: RGBColor.from_string(h)  # noqa: E731
    for e in E:
        if e["k"] in ("box", "oval"):
            shp_type = MSO_SHAPE.OVAL if e["k"] == "oval" else (MSO_SHAPE.ROUNDED_RECTANGLE if e.get("round") else MSO_SHAPE.RECTANGLE)
            if e["k"] == "box" and not e.get("fill") and not e.get("line"):
                sh = s.shapes.add_textbox(Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
            else:
                sh = s.shapes.add_shape(shp_type, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                if shp_type == MSO_SHAPE.ROUNDED_RECTANGLE:
                    sh.adjustments[0] = 0.08
                if e.get("fill"):
                    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(e["fill"])
                else:
                    sh.fill.background()
                if e.get("line") and e.get("lw", 1) > 0:
                    sh.line.color.rgb = rgb(e["line"]); sh.line.width = Pt(e.get("lw", 1.0))
                else:
                    sh.line.fill.background()
                sh.shadow.inherit = False
            if e["k"] == "box" and e.get("text"):
                tf = sh.text_frame; tf.word_wrap = True
                for m in ("margin_left", "margin_right"): setattr(tf, m, Inches(0.08))
                for m in ("margin_top", "margin_bottom"): setattr(tf, m, Inches(0.04))
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE if e["valign"] == "mid" else MSO_ANCHOR.TOP
                for i, line in enumerate(e["text"].split("\n")):
                    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    p.alignment = {"l": PP_ALIGN.LEFT, "ctr": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[e["align"]]
                    r = p.add_run(); r.text = line
                    f = r.font; f.size = Pt(e["size"]); f.name = "Arial"; f.color.rgb = rgb(e["color"])
                    f.bold = e["bold"] or (e["text"].startswith("Generated report") and i == 0)
                    f.italic = e["italic"] or (e["text"].startswith("Generated report") and i == 1)
        elif e["k"] in ("arrow", "harrow"):
            if e["k"] == "arrow":
                c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(e["x"]), Inches(e["y0"]), Inches(e["x"]), Inches(e["y1"]))
            else:
                c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(e["x0"]), Inches(e["y"]), Inches(e["x1"]), Inches(e["y"]))
            c.line.color.rgb = rgb(INK2); c.line.width = Pt(1.5)
            ln = c.line._get_or_add_ln(); tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}); ln.append(tail)
    prs.save(path)


# ---------------- preview
def build_png(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    c = lambda h: "#" + h  # noqa: E731
    for e in E:
        if e["k"] == "oval":
            ax.add_patch(Ellipse((e["x"] + e["w"] / 2, e["y"] + e["h"] / 2), e["w"], e["h"], fc=c(e["fill"]), ec="none"))
        elif e["k"] == "box":
            if e.get("fill") or e.get("line"):
                ax.add_patch(FancyBboxPatch((e["x"], e["y"]), e["w"], e["h"], boxstyle=f"round,pad=0,rounding_size={0.08 * min(e['w'], e['h']) if e['round'] else 0}",
                                            fc=c(e["fill"]) if e.get("fill") else "none", ec=c(e["line"]) if e.get("line") and e.get("lw", 1) > 0 else "none", lw=e.get("lw", 1)))
            if e.get("text"):
                ha = {"l": "left", "ctr": "center", "r": "right"}[e["align"]]
                tx = e["x"] + 0.08 if ha == "left" else (e["x"] + e["w"] / 2 if ha == "center" else e["x"] + e["w"] - 0.08)
                ty, va = (e["y"] + e["h"] / 2, "center") if e["valign"] == "mid" else (e["y"] + 0.04, "top")
                ax.text(tx, ty, e["text"], ha=ha, va=va, fontsize=e["size"], color=c(e["color"]), fontweight="bold" if e["bold"] else "normal",
                        style="italic" if e["italic"] else "normal", family="DejaVu Sans", linespacing=1.15, wrap=True)
        elif e["k"] == "arrow":
            ax.add_patch(FancyArrowPatch((e["x"], e["y0"]), (e["x"], e["y1"]), arrowstyle="-|>", mutation_scale=14, color=c(INK2), lw=1.5))
        elif e["k"] == "harrow":
            ax.add_patch(FancyArrowPatch((e["x0"], e["y"]), (e["x1"], e["y"]), arrowstyle="-|>", mutation_scale=12, color=c(INK2), lw=1.5))
    fig.savefig(path, dpi=150, facecolor="white"); plt.close(fig)


build_pptx(out / "schematic_adaptation.pptx")
try:
    build_png(out / "schematic_adaptation_preview.png")
except Exception as ex:  # preview is optional
    print("preview failed:", ex)
print("ok")
