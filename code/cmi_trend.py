"""Section IV-C, regression: change of pass@1 with CMI within the ladder of the same problem.
Linear probability model, pass (0 or 100) on CMI/10 (and its square), with a fixed effect for every model-problem pair,
so that only the Turkish prompt and the mixed versions of the same problem for the same model are compared.
Standard errors are clustered by problem. EN prompts are not included.
Usage: python cmi_trend.py"""
import os, numpy as np, pandas as pd
from scipy.stats import norm
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.read_csv(os.path.join(BASE, "results", "all_results_long.csv"), low_memory=False)
X0 = d[(d.sys == "en") & (d.set == "main") & (d.cond != "EN")].copy()
X0["mt"] = X0.m + "|" + X0.task; X0["c"] = X0.cmi / 10; X0["c2"] = X0.c ** 2; X0["y"] = 100 * X0.passed
def fit(X, cols):
    Z = X[["y"] + cols] - X.groupby("mt")[["y"] + cols].transform("mean")
    A = Z[cols].values; y = Z.y.values; Ainv = np.linalg.inv(A.T @ A); b = Ainv @ A.T @ y; e = y - A @ b
    g = pd.factorize(X.task)[0]; S = np.zeros((g.max() + 1, len(cols))); np.add.at(S, g, A * e[:, None])
    G = g.max() + 1; V = Ainv @ (S.T @ S) @ Ainv * G / (G - 1); se = np.sqrt(np.diag(V))
    return {c: (bi, bi - 1.96 * si, bi + 1.96 * si, 2 * norm.sf(abs(bi / si))) for c, bi, si in zip(cols, b, se)}
fmt = lambda t: "%+.2f pp [%+.2f, %+.2f], p = %.4f" % t
rows = []
for name, X in [("All models", X0)] + [(ds, X0[X0.dataset == ds]) for ds in ("mbpp", "humaneval")] + [(m, X0[X0.m == m]) for m in X0.m.unique()]:
    lin = fit(X, ["c"]); quad = fit(X, ["c", "c2"])
    rows.append(dict(scope=name, per_10_CMI=lin["c"][0], lo=lin["c"][1], hi=lin["c"][2], p=lin["c"][3], sq=quad["c2"][0], p_sq=quad["c2"][3]))
    print("%-18s per 10 CMI %s | squared term %+.3f (p = %.3f)" % (name, fmt(lin["c"]), quad["c2"][0], quad["c2"][3]))
pd.DataFrame(rows).round(4).to_csv("cmi_trend.csv", index=False)
