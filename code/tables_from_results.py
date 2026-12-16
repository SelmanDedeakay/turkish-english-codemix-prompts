"""Recomputes Tables IV-VIII of the paper (Table VI = the 235-problem table, Table VII = each range against EN and TR)
and the numbers of Section IV-C from results/all_results_long.csv.
Usage: python tables_from_results.py ../results/all_results_long.csv
Bootstrap intervals use a fixed seed; they can differ from the paper in the last digit."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
d = pd.read_csv(sys.argv[1], low_memory=False)
d = d[d.sys == "en"]
B = ["0–10", "10–20", "20–30", "30+"]
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Qwen2.5-Coder-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-4B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B"]
main = d[d.set == "main"]
base = main[main.cond.isin(["EN", "TR"])].pivot_table(index=["m", "task"], columns="cond", values="passed", aggfunc="first")
ctl = d[d.set == "control"].pivot_table(index=["m", "task"], columns="bin", values="passed", aggfunc="first")
cm = main[main.cond == "CM"]
# representative version of a problem in a range = the version with the highest CMI in that range
rep = cm.sort_values(["cmi", "k"], kind="stable").groupby(["m", "task", "bin"]).tail(1).set_index(["m", "task", "bin"]).passed.unstack("bin")
J = base.join(ctl).join(rep).reset_index()
rng = np.random.default_rng(0)
def ci(v, n=2000):
    v = np.asarray(v, float); bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
fmt = lambda t: "%+.1f [%+.1f, %+.1f]" % t
print("\n=== Table IV: pass@1 (%) ===")
t3 = J.groupby("m")[["EN", "EN_PARA", "EN_BT", "TR"] + B].mean().loc[ORDER] * 100
t3.loc["Mean of models"] = t3.mean(); t3.loc["Problems"] = [J[J.m == ORDER[0]][c].notna().sum() for c in t3.columns]
print(t3.round(1).to_string())
print("\n=== Table V: parts of the EN-TR difference (pp, 95% CI), mean over models per problem ===")
T = J.groupby("task")[["EN", "EN_PARA", "EN_BT", "TR"]].mean()
ok = d[(d.set == "control")].groupby("task").ctrl_ok.all()
subsets = {"All (664)": T.index, "Verified": ok[ok].index, "MBPP": [t for t in T.index if t.startswith("mbpp")], "HumanEval": [t for t in T.index if t.startswith("humaneval")]}
for name, idx in subsets.items():
    x = T.loc[idx]
    print("%-12s n=%d  wording %s | translation %s | language %s | total %s" % (name, len(x), fmt(ci(x.EN - x.EN_PARA)), fmt(ci(x.EN_PARA - x.EN_BT)), fmt(ci(x.EN_BT - x.TR)), fmt(ci(x.EN - x.TR))))
print("\n=== Table VII: each CMI range against EN and TR on the same problems (mean over models per problem) ===")
rows = []
for b in B:
    x = J[J[b].notna()].groupby("task")[[b, "EN", "TR"]].mean()
    rows.append(dict(range=b, problems=len(x), in_range=100 * x[b].mean(), EN=100 * x.EN.mean(), TR=100 * x.TR.mean(), to_EN=fmt(ci(x[b] - x.EN)), to_TR=fmt(ci(x[b] - x.TR)), p_TR=wilcoxon(x[b] - x.TR).pvalue))
t5 = pd.DataFrame(rows); t5["p_TR_holm"] = multipletests(t5.p_TR, method="holm")[1]
print(t5.round(3).to_string(index=False))
print("\n=== Table VIII: recovery and break rate (model-problem pairs) ===")
for b in B:
    x = J[J[b].notna()]; gap = x[(x.EN == 1) & (x.TR == 0)]; trp = x[x.TR == 1]
    print("%-6s recovered %d/%d = %.1f%% | broken %d/%d = %.1f%%" % (b, gap[b].sum(), len(gap), 100 * gap[b].mean(), (1 - trp[b]).sum(), len(trp), 100 * (1 - trp[b]).mean()))
print("\n=== Table VI: 235 problems that have a version in all four ranges: pass@1 (%) on the same problems ===")
F = J.dropna(subset=B); assert F.task.nunique() == 235
t = F.groupby("m")[["EN", "TR"] + B].mean().loc[ORDER] * 100; t.loc["Mean of models"] = t.mean()
print(t.round(1).to_string())
t.round(1).to_csv("subset235_table.csv", encoding="utf-8-sig")
F[["m", "task", "EN", "TR"] + B].rename(columns={"m": "model"}).astype({c: int for c in ["EN", "TR"] + B}).to_csv("subset235_problem_level.csv", index=False, encoding="utf-8-sig")

# ---- Section IV-C: selection effect, the 235-problem subset, and multiplicity-adjusted tests (added in revision) ----
rng2 = np.random.default_rng(0)
def boot(v, n=2000):
    v = np.asarray(v, float); return np.array([rng2.choice(v, len(v)).mean() for _ in range(n)])
print("\n=== Section IV-C: selection effect (mean over models per problem, %) ===")
TRall = 100 * J.TR.mean()
for b in B:
    s_ = J[J[b].notna()]
    print("%-6s problems=%d  EN on subset %.1f  TR on subset %.1f  range %.1f | range - all TR %.1f = selection %.1f + mixing %.1f" % (
        b, s_.task.nunique(), 100 * s_.EN.mean(), 100 * s_.TR.mean(), 100 * s_[b].mean(), 100 * s_[b].mean() - TRall, 100 * s_.TR.mean() - TRall, 100 * (s_[b].mean() - s_.TR.mean())))
print("\n=== Section IV-C: 235 problems, each range against EN and TR (pp, 95% CI; Wilcoxon p, Holm) ===")
F2 = J.dropna(subset=B); out = []
for b in B:
    x = F2.groupby("task")[[b, "EN", "TR"]].mean()
    for ref in ["EN", "TR"]:
        v = (x[b] - x[ref]).values; bs = boot(v)
        out.append(dict(range=b, ref=ref, problems=len(v), diff=100 * v.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), p=wilcoxon(v).pvalue))
o = pd.DataFrame(out)
for ref in ["EN", "TR"]:
    m = o.ref == ref; o.loc[m, "p_holm"] = multipletests(o[m].p, method="holm")[1]
print(o.round(3).to_string(index=False))
print("\n=== Section IV-C: ranges against TR, all problems that reach each range: 95% and Bonferroni 98.75% bootstrap CI,")
print("    Wilcoxon signed-rank and sign-flip permutation test of the mean (Holm over the four ranges) ===")
out = []
for b in B:
    x = J[J[b].notna()].groupby("task")[[b, "TR"]].mean(); v = (x[b] - x.TR).values; bs = boot(v)
    flips = np.array([(v * rng2.choice([-1, 1], len(v))).mean() for _ in range(20000)])
    out.append(dict(range=b, problems=len(v), diff=100 * v.mean(), lo95=100 * np.percentile(bs, 2.5), hi95=100 * np.percentile(bs, 97.5),
                    lo98_75=100 * np.percentile(bs, 0.625), hi98_75=100 * np.percentile(bs, 99.375),
                    p_wilcoxon=wilcoxon(v).pvalue, p_permutation=(np.abs(flips) >= abs(v.mean())).mean()))
o = pd.DataFrame(out)
o["p_wilcoxon_holm"] = multipletests(o.p_wilcoxon, method="holm")[1]; o["p_permutation_holm"] = multipletests(o.p_permutation, method="holm")[1]
print(o.round(3).to_string(index=False))
