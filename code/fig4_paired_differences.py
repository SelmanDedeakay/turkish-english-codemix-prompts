"""Fig. 4 of the paper: paired difference of each CMI range to pure English (a) and to pure Turkish (b)
for each model, with 95% bootstrap intervals, from tables/R2_paired_all.csv.
Each range is compared with the English and Turkish prompts of the problems that reach it.
Usage: python fig4_paired_differences.py   (writes fig4_paired_differences.png to the current folder)"""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
r = pd.read_csv(os.path.join(BASE, "tables", "R2_paired_all.csv"), encoding="utf-8-sig")
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B"]
RANGES = ["0–10", "10–20", "20–30", "30+"]
STYLE = {"0–10": ("#84B9F3", "o"), "10–20": ("#338CED", "s"), "20–30": ("#1B64BE", "^"), "30+": ("#0E3D7E", "D")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "ps.fonttype": 42, "pdf.fonttype": 42, "font.size": 12})
fig, axes = plt.subplots(2, 1, figsize=(5.0, 7.0), dpi=290, gridspec_kw={"hspace": 0.28})
off = {b: -0.24 + 0.16 * i for i, b in enumerate(RANGES)}
for ax, key, title in [(axes[0], "EN", "(a)"), (axes[1], "TR", "(b)")]:
    if key == "EN":
        ax.axvspan(-5, 5, color="#EEEEEE", zorder=0)
    ax.axvline(0, color="black", lw=1.2, zorder=1)
    for i, m in enumerate(ORDER):
        for b in RANGES:
            row = r[(r.model == m) & (r.range == b)].iloc[0]
            y = i + off[b]; c, mk = STYLE[b]
            ax.plot([row[f"d_{key}_lo"], row[f"d_{key}_hi"]], [y, y], color=c, lw=1.6, zorder=2)
            ax.plot(row[f"d_{key}"], y, marker=mk, color=c, ms=6, zorder=3, ls="none")
        if i:
            ax.axhline(i - 0.5, color="#D9D9D9", lw=0.8, zorder=0)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER); ax.set_ylim(len(ORDER) - 0.5, -0.5)
    ax.grid(axis="x", color="#D9D9D9", lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12)
axes[1].set_xlabel("Difference in pass@1 (pp)")
from matplotlib.ticker import FormatStrFormatter
for ax in axes: ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
handles = [Line2D([], [], color=STYLE[b][0], marker=STYLE[b][1], ms=6, lw=1.6, label=f"CMI {b}") for b in RANGES]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.6, 1.0), fontsize=11, columnspacing=1.0, handletextpad=0.4)
fig.subplots_adjust(left=0.33, right=0.97, top=0.885, bottom=0.075)
fig.savefig("fig4_paired_differences.png", dpi=600); fig.savefig("Fig4.eps")
print("saved fig4_paired_differences.png")
