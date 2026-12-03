"""Section IV-A: MBPP with and without the test assertions in the prompt.
Compares results/all_results_long.csv (MBPP prompts without assertions; the function signature is shown instead)
with results/mbpp_with_asserts_long.csv (first version of the experiment: description + three assertions), same 500 problems,
same ten models, same scoring with the three assertions.
Usage: python assert_comparison.py"""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B"]
B = ["0–10", "10–20", "20–30", "30+"]
def table(path):
    d = pd.read_csv(path, low_memory=False); d = d[(d.sys == "en") & (d.set == "main") & (d.dataset == "mbpp")]
    base = d[d.cond.isin(["EN", "TR"])].pivot_table(index=["m", "task"], columns="cond", values="passed", aggfunc="first")
    cm = d[d.cond == "CM"]; rep = cm.sort_values(["cmi", "k"], kind="stable").groupby(["m", "task", "bin"]).tail(1).set_index(["m", "task", "bin"]).passed.unstack("bin")
    return base.join(rep), d.groupby("m").truncated.mean() * 100
N, trN = table(os.path.join(BASE, "results", "all_results_long.csv"))
A, trA = table(os.path.join(BASE, "results", "mbpp_with_asserts_long.csv"))
rng = np.random.default_rng(0)
def ci(v, n=2000):
    v = np.asarray(v, float); bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
fmt = lambda t: "%+.1f [%+.1f, %+.1f]" % t
print("=== MBPP pass@1 (%) by model: with assertions in the prompt | without (signature only) ===")
rows = []
for m in ORDER:
    a, n = A.loc[m], N.loc[m]
    rows.append(dict(model=m, EN_with=100 * a.EN.mean(), TR_with=100 * a.TR.mean(), gap_with=100 * (a.EN - a.TR).mean(),
                     EN_without=100 * n.EN.mean(), TR_without=100 * n.TR.mean(), gap_without=100 * (n.EN - n.TR).mean(),
                     trunc_with=trA[m], trunc_without=trN[m]))
T = pd.DataFrame(rows).set_index("model"); T.loc["Mean of models"] = T.mean()
print(T.round(1).to_string())
for name, X in (("with assertions", A), ("without assertions", N)):
    P = X.groupby("task")[["EN", "TR"] + B].mean()
    print("\n== %s (mean over models per problem) | EN %.1f | TR %.1f | EN-TR %s" % (name, 100 * P.EN.mean(), 100 * P.TR.mean(), fmt(ci(P.EN - P.TR))))
    rows = []
    for b in B:
        x = P[P[b].notna()]; v = (x[b] - x.TR).values
        rows.append(dict(range=b, problems=len(x), to_TR=fmt(ci(v)), to_EN=fmt(ci(x[b] - x.EN)), p=wilcoxon(v).pvalue))
    t = pd.DataFrame(rows); t["p_holm"] = multipletests(t.p, method="holm")[1]; print(t.round(3).to_string(index=False))
PA = A.groupby("task")[["EN", "TR"]].mean(); PN = N.groupby("task")[["EN", "TR"]].mean()
print("\nchange of the EN-TR difference (without minus with assertions): %s" % fmt(ci((PN.EN - PN.TR) - (PA.EN - PA.TR))))
print("change of EN pass@1: %s | change of TR pass@1: %s" % (fmt(ci(PN.EN - PA.EN)), fmt(ci(PN.TR - PA.TR))))
