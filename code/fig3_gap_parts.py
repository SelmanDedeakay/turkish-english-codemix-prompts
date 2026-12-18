"""Fig. 3 of the paper: parts of the difference between English and Turkish for each model (pp, 95% bootstrap intervals),
from tables/C1_gap_decomposition_long.csv (all 664 problems).
Usage: python fig3_gap_parts.py   (writes fig3_gap_parts.png to the current folder)"""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
c = pd.read_csv(os.path.join(BASE, "tables", "C1_gap_decomposition_long.csv"), encoding="utf-8-sig")
c = c[c.subset == "all tasks"]
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B", "ALL MODELS (task mean)"]
LABEL = {"ALL MODELS (task mean)": "All models"}
PARTS = [("wording familiarity (EN − EN-PARA)", "Wording (EN − EN-PARA)", "#2A7DE1"),
         ("translation loss (EN-PARA − EN-BT)", "Translation (EN-PARA − EN-BT)", "#F37735"),
         ("prompt language (EN-BT − TR)", "Language (EN-BT − TR)", "#00B894")]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "ps.fonttype": 42, "pdf.fonttype": 42, "font.size": 12})
fig, ax = plt.subplots(figsize=(5.0, 5.6), dpi=290)
h = 0.26
for i, m in enumerate(ORDER):
    for j, (step, lab, col) in enumerate(PARTS):
        r = c[(c.model == m) & (c.step == step)].iloc[0]; y = i + (j - 1) * h
        ax.barh(y, r["diff"], height=h, color=col, hatch=["", "///", "..."][j], edgecolor="white", lw=0, label=lab if i == 0 else None, zorder=2)   # patterns in addition to colours
        ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3, zorder=3)
ax.axhline(len(ORDER) - 1.5, color="#777777", ls=":", lw=1)
ax.axvline(0, color="black", lw=1.2, zorder=1)
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([LABEL.get(m, m) for m in ORDER]); ax.set_ylim(len(ORDER) - 0.5, -0.5)
ax.grid(axis="x", color="#D9D9D9", lw=0.8, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlabel("Difference in pass@1 (pp)")
fig.legend(loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.6, 1.0), fontsize=11.5)
fig.subplots_adjust(left=0.33, right=0.97, top=0.85, bottom=0.09)
fig.savefig("fig3_gap_parts.png", dpi=600); fig.savefig("Fig3.eps")
print("saved fig3_gap_parts.png")
