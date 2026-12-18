"""Fig. 2 of the paper: outcome of the failed answers (% of answers), (a) for each condition, all models together
(tables/R6_error_types.csv), and (b) for each model with English and Turkish prompts (results/all_results_long.csv).
Usage: python fig2_error_types.py (writes fig2_error_types.png)."""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
r = pd.read_csv(os.path.join(BASE, "tables", "R6_error_types.csv"), encoding="utf-8-sig").set_index("bin")
r = r.loc[["EN", "TR", "0–10", "10–20", "20–30", "30+"]]
d = pd.read_csv(os.path.join(BASE, "results", "all_results_long.csv"), low_memory=False)
x = d[(d.sys == "en") & (d.set == "main") & d.cond.isin(["EN", "TR"])].copy()
g = pd.read_csv(os.path.join(BASE, "results", "gemma2048_random_order_long.csv"), low_memory=False)          # run 4: Gemma-4-E4B with 2,048 new tokens
g = g[(g.m == "gemma-4-E4B-it") & (g.sys == "en") & (g.set == "main") & g.cond.isin(["EN", "TR"])].drop_duplicates("id").copy()
g["m"] = "Gemma-4-E4B (2,048)"
x = pd.concat([x.replace({"m": {"Gemma-4-E4B": "Gemma-4-E4B (768)"}}), g])
KEEP = {"AssertionError", "TypeError", "NameError", "SyntaxError", "Timeout", "pass"}
x["e"] = x.err.where(x.err.isin(KEEP), "OtherRuntimeError")
m = x.groupby(["m", "cond"]).e.value_counts(normalize=True).mul(100).unstack().fillna(0)
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B (768)", "Gemma-4-E4B (2,048)", "Turkish-Llama-8B"]
PARTS = [("AssertionError", "Test failed (AssertionError)", "#1B64BE"), ("TypeError", "TypeError", "#84B9F3"),
         ("NameError", "NameError", "#00B894"), ("OtherRuntimeError", "Other runtime error", "#F37735"),
         ("SyntaxError", "Syntax error", "#C44E52"), ("Timeout", "Timeout", "#7F7F7F")]
HATCH = {"AssertionError": "", "TypeError": "///", "NameError": "...", "OtherRuntimeError": "\\\\\\", "SyntaxError": "xxx", "Timeout": "---"}   # patterns in addition to colours
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "ps.fonttype": 42, "pdf.fonttype": 42, "font.size": 12})
fig, (a, b) = plt.subplots(2, 1, figsize=(5.0, 8.4), dpi=290, gridspec_kw={"height_ratios": [6, 23], "hspace": 0.18})
def bars(ax, rows, ys, labels):
    left = pd.Series(0.0, index=range(len(rows)))
    for col, lab, c in PARTS:
        v = [row.get(col, 0) for row in rows]
        ax.barh(ys, v, left=left, height=0.72 if ax is a else 0.38, color=c, hatch=HATCH[col], edgecolor="white", lw=0, label=lab if ax is a else None, zorder=2); left += v
    for y, t in zip(ys, left): ax.text(t + 0.6, y, "%.1f" % t, va="center", fontsize=10.5)
    ax.set_xlim(0, 80); ax.grid(axis="x", color="#D9D9D9", lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
rows = [r.loc[i] for i in r.index]; ya = list(range(len(rows)))
bars(a, rows, ya, None); a.set_yticks(ya); a.set_yticklabels(["EN", "TR", "CMI 0–10", "CMI 10–20", "CMI 20–30", "CMI 30+"]); a.invert_yaxis()
a.set_title("(a)", loc="left", fontsize=12)
rows, yb, ticks = [], [], []
for i, mm in enumerate(ORDER):
    for j, c in enumerate(["EN", "TR"]):
        rows.append(m.loc[(mm, c)]); yb.append(i + (j - 0.5) * 0.4)
bars(b, rows, yb, None)
b.set_yticks(range(len(ORDER))); b.set_yticklabels(ORDER); b.set_ylim(len(ORDER) - 0.5, -0.5)
for i in range(len(ORDER)):
    b.text(-0.6, i - 0.2, "EN", ha="right", va="center", fontsize=10, color="#555555"); b.text(-0.6, i + 0.2, "TR", ha="right", va="center", fontsize=10, color="#555555")
    if i: b.axhline(i - 0.5, color="#D9D9D9", lw=0.8, zorder=0)
b.tick_params(axis="y", pad=22)
b.set_title("(b)", loc="left", fontsize=12)
b.set_xlabel("Failed answers (%)")
fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.55, 1.0), columnspacing=1.0, handletextpad=0.4)
fig.subplots_adjust(left=0.45, right=0.97, top=0.865, bottom=0.065)
fig.savefig("fig2_error_types.png", dpi=600); fig.savefig("Fig2.eps"); print("saved fig2_error_types.png")
