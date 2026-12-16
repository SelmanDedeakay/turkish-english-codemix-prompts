"""Parts of the difference between English and Turkish for each model (Fig. 3) and for all models (Table V):
wording (EN - EN-PARA), translation (EN-PARA - EN-BT), prompt language (EN-BT - TR).
Usage: python gap_decomposition.py   (reads results/all_results_long.csv; writes tables/C1_gap_decomposition.csv and
tables/C1_gap_decomposition_long.csv, which fig3_gap_parts.py reads). Problem-level bootstrap, 2,000 resamples, seed 0."""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.read_csv(os.path.join(BASE, "results", "all_results_long.csv"), low_memory=False); d = d[d.sys == "en"]
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B"]
C4 = ["EN", "EN_PARA", "EN_BT", "TR"]; POOLED = "ALL MODELS (task mean)"
STEPS = [("EN", "EN_PARA", "wording familiarity (EN − EN-PARA)"), ("EN_PARA", "EN_BT", "translation loss (EN-PARA − EN-BT)"),
         ("EN_BT", "TR", "prompt language (EN-BT − TR)"), ("EN", "TR", "total gap (EN − TR)")]
x = d[d.cond.isin(C4) & d.set.isin(["main", "control"])]
W = x.pivot_table(index=["m", "task", "dataset"], columns="cond", values="passed", aggfunc="first")[C4].dropna().reset_index()
ok = d[d.set == "control"].groupby("task").ctrl_ok.all(); OK = set(ok[ok].index)
rng = np.random.default_rng(0)
def paired(a, b, binary):
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a); df = a - b
    bs = df[rng.integers(0, n, (2000, n))].mean(1) * 100
    if binary: s, l = int((df > 0).sum()), int((df < 0).sum()); p = binomtest(s, s + l).pvalue if s + l else 1.0     # exact McNemar
    else: p = wilcoxon(df[df != 0]).pvalue if (df != 0).any() else 1.0
    return dict(n=n, diff=df.mean() * 100, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p)
def decomp(Wx, label):
    wide, long = [], []
    for m in ORDER + [POOLED]:
        S = Wx[Wx.m == m] if m != POOLED else Wx.groupby("task")[C4].mean()
        row = dict(subset=label, model=m, n_tasks=len(S), **{c: round(100 * S[c].mean(), 1) for c in C4})
        for a, b, name in STEPS:
            e = paired(S[a], S[b], m != POOLED)
            row[name] = f"{e['diff']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"
            long.append(dict(subset=label, model=m, step=name, n_tasks=e["n"], diff=e["diff"], lo=e["lo"], hi=e["hi"], p=e["p"]))
        wide.append(row)
    return pd.DataFrame(wide), pd.DataFrame(long)
parts = [decomp(W, "all tasks"), decomp(W[W.task.isin(OK)], "controls verified")] + [decomp(g, ds) for ds, g in W.groupby("dataset")]
wide = pd.concat([p[0] for p in parts], ignore_index=True); long = pd.concat([p[1] for p in parts], ignore_index=True).round(4)
os.makedirs(os.path.join(BASE, "tables"), exist_ok=True)
wide.to_csv(os.path.join(BASE, "tables", "C1_gap_decomposition.csv"), index=False, encoding="utf-8-sig")
long.to_csv(os.path.join(BASE, "tables", "C1_gap_decomposition_long.csv"), index=False, encoding="utf-8-sig")
print(wide[wide.subset == "all tasks"].drop(columns="subset").to_string(index=False))
print(wide[wide.model == POOLED].drop(columns="model").to_string(index=False))
