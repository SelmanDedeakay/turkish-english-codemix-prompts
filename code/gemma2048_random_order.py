"""Run 4 (second report, items 2 and 4): Gemma-4-E4B with 2,048 new tokens and the random switching orders.
Reads results/all_results_long.csv (runs 1-3) and results/gemma2048_random_order_long.csv (run 4).
Usage: python gemma2048_random_order.py"""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
B = ["0–10", "10–20", "20–30", "30+"]
NAME = {"gemma-4-E4B-it": "Gemma-4-E4B", "Turkish-Llama-8b-v0.1": "Turkish-Llama-8B"}
old = pd.read_csv(os.path.join(BASE, "results", "all_results_long.csv"), low_memory=False)
new = pd.read_csv(os.path.join(BASE, "results", "gemma2048_random_order_long.csv"), low_memory=False)
new["m"] = new.m.replace(NAME)
for d in (old, new):
    d["apos"] = d.apos.astype(str).eq("True")
    d.drop_duplicates(["m", "sys", "set", "id"], inplace=True)
old = old[old.sys == "en"]; new = new[new.sys == "en"]
rng = np.random.default_rng(0)
def boot(v, n=2000):
    v = np.asarray(v, float); return np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
def ci(v):
    b = boot(v); return 100 * np.mean(v), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
fmt = lambda t: "%.1f [%.1f, %.1f]" % t

def wide(d):
    """per model and task: EN, TR, representative mixed version per range (highest CMI, ties by k), controls"""
    main = d[(d.set == "main")]
    base = main[main.cond.isin(["EN", "TR"])].pivot_table(index=["m", "task"], columns="cond", values="passed", aggfunc="first")
    cm = main[(main.cond == "CM") & (main.order == "tier") & main.apos]
    rep = cm.sort_values(["cmi", "k"], kind="stable").groupby(["m", "task", "bin"]).tail(1).set_index(["m", "task", "bin"]).passed.unstack("bin")
    ctl = d[d.set == "control"].pivot_table(index=["m", "task"], columns="bin", values="passed", aggfunc="first")
    return base.join(rep).join(ctl)

print("=================== ITEM 4: Gemma-4-E4B, 768 vs 2,048 new tokens")
G7 = old[old.m == "Gemma-4-E4B"]; G20 = new[new.m == "Gemma-4-E4B"]
for lab, g in (("768", G7), ("2048", G20)):
    mm = g[(g.set == "main")]
    print(lab, "truncated: all main %.2f%%;" % (100 * mm.truncated.astype(str).eq("True").mean()),
          "; ".join("%s %s %.1f%%" % (ds, c, 100 * mm[(mm.dataset == ds) & (mm.cond == c)].truncated.astype(str).eq("True").mean())
                    for ds in ("mbpp", "humaneval") for c in ("EN", "TR")))
W7, W20 = wide(G7).loc["Gemma-4-E4B"], wide(G20).loc["Gemma-4-E4B"]
for lab, W in (("768", W7), ("2048", W20)):
    print(lab, "EN %.1f TR %.1f" % (100 * W.EN.mean(), 100 * W.TR.mean()), "TR-EN", fmt(ci(W.TR - W.EN)),
          "| HE", fmt(ci((W.TR - W.EN)[W.index.str.startswith("humaneval")])), "| MBPP", fmt(ci((W.TR - W.EN)[W.index.str.startswith("mbpp")])))
    w = W.dropna(subset=["TR", "EN"]); d_ = (w.TR - w.EN).values; s = int((d_ > 0).sum()); l = int((d_ < 0).sum())
    from scipy.stats import binomtest; print("    McNemar exact p = %.4f (TR better %d, EN better %d)" % (binomtest(s, s + l).pvalue if s + l else 1, s, l))
    for b in B:
        x = W[W[b].notna()]; print("    %s n=%d to EN %s to TR %s" % (b, len(x), fmt(ci(x[b] - x.EN)), fmt(ci(x[b] - x.TR))))
    x = W.dropna(subset=["EN_PARA", "EN_BT"])
    print("    contrasts: wording %s translation %s language %s" % (fmt(ci(x.EN - x.EN_PARA)), fmt(ci(x.EN_PARA - x.EN_BT)), fmt(ci(x.EN_BT - x.TR))))
# reproducibility: answers that did not reach 768 tokens should be the same with 2,048 (greedy)
a = G7[G7.set.isin(["main", "control"])][["id", "passed", "n_out", "truncated"]]; b = G20[G20.set.isin(["main", "control"])][["id", "passed", "n_out"]]
j = a.merge(b, on="id", suffixes=("_768", "_2048"))
nt = j[~j.truncated.astype(str).eq("True")]
print("matched answers %d; not truncated at 768: %d; same outcome %.2f%%; same length %.2f%%" % (len(j), len(nt), 100 * (nt.passed_768 == nt.passed_2048).mean(), 100 * (nt.n_out_768 == nt.n_out_2048).mean()))
tr = j[j.truncated.astype(str).eq("True")]
print("truncated at 768: %d; solved at 768 %.1f%%, at 2048 %.1f%%; mean length at 2048 %.0f tokens" % (len(tr), 100 * tr.passed_768.mean(), 100 * tr.passed_2048.mean(), tr.n_out_2048.mean()))
# pooled ten-model results with Gemma at 2,048
Wall = wide(old); Wg = wide(G20)
Wall = pd.concat([Wall.drop(index="Gemma-4-E4B", level=0), Wg])
TM = Wall.groupby("task").mean()
print("ten models, Gemma at 2048: EN %.1f TR %.1f gap %s" % (100 * TM.EN.mean(), 100 * TM.TR.mean(), fmt(ci(TM.EN - TM.TR))))
rows = []
for b in B:
    x = Wall[Wall[b].notna()].groupby("task")[[b, "TR", "EN"]].mean(); v = (x[b] - x.TR).values
    rows.append(dict(range=b, n=len(x), to_EN=fmt(ci(x[b] - x.EN)), to_TR=fmt(ci(v)), p=wilcoxon(v).pvalue))
t = pd.DataFrame(rows); t["p_holm"] = multipletests(t.p, method="holm")[1]; print(t.round(4).to_string(index=False))
x = Wall.dropna(subset=["EN_PARA", "EN_BT"]).groupby("task").mean()
print("contrasts (ten models): wording %s translation %s language %s" % (fmt(ci(x.EN - x.EN_PARA)), fmt(ci(x.EN_PARA - x.EN_BT)), fmt(ci(x.EN_BT - x.TR))))

print("\n=================== ITEM 2: random switching orders")
ORDER_MODELS = ["Qwen2.5-3B", "Qwen2.5-7B", "Llama-3.2-3B", "Llama-3.1-8B", "Qwen3-8B", "Gemma-4-E4B", "Turkish-Llama-8B"]
def src(m): return G20 if m == "Gemma-4-E4B" else old[old.m == m]
tier = pd.concat([src(m)[(src(m).set == "main") & (src(m).cond == "CM") & (src(m).order == "tier") & src(m).apos] for m in ORDER_MODELS])
trp = pd.concat([src(m)[(src(m).set == "main") & (src(m).cond == "TR")] for m in ORDER_MODELS])
rnd = pd.concat([old[(old.set == "order") & old.m.isin(ORDER_MODELS)], new[(new.set == "order") & new.m.isin(ORDER_MODELS)]])
rnd = rnd.drop_duplicates(["m", "id"])
print(rnd.groupby(["m", "order"]).size().unstack())
SEQ = ["random", "random2", "random3"]
# (a) same problem, same number of switched terms: standard order minus random order
J = tier[["m", "task", "k", "passed", "cmi"]].merge(rnd[["m", "task", "k", "order", "passed", "cmi"]], on=["m", "task", "k"], suffixes=("_tier", "_rand"))
print("matched pairs", len(J), "mean CMI tier %.1f random %.1f" % (J.cmi_tier.mean(), J.cmi_rand.mean()))
def taskdiff(df): return df.groupby("task").apply(lambda g: (g.passed_tier - g.passed_rand).mean()).values
print("ALL models, all sequences: tier - random %s" % fmt(ci(taskdiff(J))))
for s in SEQ: print("  sequence %s: %s" % (s, fmt(ci(taskdiff(J[J.order == s])))))
for m in ORDER_MODELS:
    v = taskdiff(J[J.m == m]); print("  %-17s %s  (pass tier %.1f, random %.1f)" % (m, fmt(ci(v)), 100 * J[J.m == m].passed_tier.mean(), 100 * J[J.m == m].passed_rand.mean()))
# (b) within-problem CMI slope (linear probability model, model-problem fixed effects, SE clustered by problem)
def slope(df):
    df = df.copy(); df["g"] = df.m + "|" + df.task; df["x"] = df.cmi / 10
    df = df[df.groupby("g").x.transform("nunique") > 1]
    df["xd"] = df.x - df.groupby("g").x.transform("mean"); df["yd"] = df.passed - df.groupby("g").passed.transform("mean")
    beta = (df.xd * df.yd).sum() / (df.xd ** 2).sum(); e = df.yd - beta * df.xd
    sc = (df.xd * e).groupby(df.task).sum(); G = len(sc); se = np.sqrt(G / (G - 1) * (sc ** 2).sum()) / (df.xd ** 2).sum()
    return 100 * beta, 100 * (beta - 1.96 * se), 100 * (beta + 1.96 * se)
base_tr = trp[["m", "task", "passed"]].assign(cmi=0.0)
print("CMI slope (pp per 10 CMI): standard order %s" % fmt(slope(pd.concat([base_tr, tier[["m", "task", "passed", "cmi"]]]))))
for s in SEQ + ["all"]:
    r = rnd if s == "all" else rnd[rnd.order == s]
    if s == "all":
        parts = [pd.concat([base_tr.assign(m=base_tr.m + "/" + q), r[r.order == q][["m", "task", "passed", "cmi"]].assign(m=r[r.order == q].m + "/" + q)]) for q in SEQ]
        print("  random orders together %s" % fmt(slope(pd.concat(parts))))
    else:
        print("  %s %s" % (s, fmt(slope(pd.concat([base_tr, r[["m", "task", "passed", "cmi"]]])))))
# (c) gain over Turkish by range, representative version (highest CMI) of each order
def gain(cm):
    rep = cm.sort_values(["cmi", "k"], kind="stable").groupby(["m", "task", "bin"]).tail(1).pivot_table(index=["m", "task"], columns="bin", values="passed")
    W = rep.join(trp.set_index(["m", "task"]).passed.rename("TR"))
    return {b: W[W[b].notna()].groupby("task")[[b, "TR"]].mean().pipe(lambda x: ci(x[b] - x.TR)) for b in B}
gt = gain(tier); print("gain over TR, standard order (7 models):", "; ".join("%s %s" % (b, fmt(gt[b])) for b in B))
for s in SEQ:
    gr = gain(rnd[rnd.order == s]); print("gain over TR, %s:" % s, "; ".join("%s %s" % (b, fmt(gr[b])) for b in B))
