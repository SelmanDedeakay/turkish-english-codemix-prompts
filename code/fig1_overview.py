"""Fig. 1 of the paper: overview of the study. Usage: python fig1_overview.py (writes fig1_overview.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "ps.fonttype": 42, "pdf.fonttype": 42})
W, H = 1093 / 200, 1656 / 200
fig = plt.figure(figsize=(W, H), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
boxes = [("Benchmarks", ["MBPP (500 problems) and HumanEval (164 problems)"]),
         ("Turkish translation", ["Description translated; technical terms marked", "with their English equivalents"]),
         ("Step-by-step switching", ["Terms switched to English one at a time", "(K terms → K mixed versions)"]),
         ("CMI and ranges", ["CMI of every version; ranges 0–10, 10–20, 20–30, 30+"]),
         ("Prompt sets", ["English (664) · Turkish (664) · Mixed (3,283)", "Controls: EN-PARA · EN-BT · TR-PARA"]),
         ("Generation and execution", ["10 open-weight models, temperature 0, zero-shot", "Code run with hidden tests; pass@1 and token count"]),
         ("Analyses", ["Paired tests · EN–TR parts · Regression", "Recovery/break · Stability · Term effects"])]
x0, x1 = 0.44, 5.27; y = 0.12; gap = 0.215
for i, (title, lines) in enumerate(boxes):
    h = 0.80 if len(lines) == 1 else 1.02
    hl = i == 4
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.06", lw=1.6,
                                ec="#1565C0" if hl else "#9E9E9E", fc="#EAF2FC" if hl else "#F3F3F3"))
    ax.text((x0 + x1) / 2, y + 0.2, title, ha="center", va="center", fontsize=15, fontweight="bold", color="#1565C0" if hl else "#1A1A1A")
    for j, l in enumerate(lines):
        ax.text((x0 + x1) / 2, y + 0.56 + 0.22 * j, l, ha="center", va="center", fontsize=12.8, color="#1A1A1A")
    if i < len(boxes) - 1:
        ax.annotate("", xy=((x0 + x1) / 2, y + h + gap - 0.005), xytext=((x0 + x1) / 2, y + h), arrowprops=dict(arrowstyle="-|>", color="#616161", lw=1.4))
    boxes[i] = (y, h); y += h + gap
for label, a, b in (("DATA", 0, 3), ("PROMPTS", 4, 4), ("EVALUATION", 5, 6)):
    top = boxes[a][0]; bot = boxes[b][0] + boxes[b][1]
    ax.text(0.17, (top + bot) / 2, label, rotation=90, ha="center", va="center", fontsize=12, color="#757575", fontweight="bold")
fig.savefig("fig1_overview.png", dpi=600); fig.savefig("Fig1.eps"); print("saved fig1_overview.png")
