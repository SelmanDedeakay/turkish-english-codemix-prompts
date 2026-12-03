"""MBPP+ rescoring (Section IV-A): the answers that the models generated for the MBPP problems (prompts without the
test assertions) are scored again with the extended tests of MBPP+ (EvalPlus), without generating new answers.

Default (no arguments): reads results/mbppplus_rescored_long.csv and prints the numbers used in the paper.
  python mbppplus_rescore.py --with-asserts   prints the same summary for the first version of the experiment, in which
  the MBPP prompts showed the three test assertions (results/mbppplus_rescored_with_asserts_long.csv, eight models).
  python mbppplus_rescore.py
Full rescoring (needs `pip install evalplus` and MbppPlus.jsonl of EvalPlus v0.2.0,
https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz, unzipped):
  python mbppplus_rescore.py --rescore path/to/MbppPlus.jsonl
  The programs are executed one at a time; running several evalplus checks in parallel on a small machine
  produced false failures in our tests.
Only the 224 MBPP+ problems that are among our 500 MBPP problems are used; 3 of them (Mbpp/160, 166, 167) are left out
because MBPP+ renamed the function, which leaves 221 problems. A program counts as solved under MBPP+ when it passes
both the base and the extended tests."""
import os, sys, re, gzip, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(BASE, "results", "mbppplus_rescored_with_asserts_long.csv" if "--with-asserts" in sys.argv else "mbppplus_rescored_long.csv")
MODELS = {"Qwen2.5-1.5B": "Qwen__Qwen2.5-1.5B-Instruct", "Qwen2.5-3B": "Qwen__Qwen2.5-3B-Instruct", "Qwen2.5-7B": "Qwen__Qwen2.5-7B-Instruct",
          "Qwen2.5-Coder-7B": "Qwen__Qwen2.5-Coder-7B-Instruct", "Llama-3.2-3B": "meta-llama__Llama-3.2-3B-Instruct",
          "Llama-3.1-8B": "meta-llama__Llama-3.1-8B-Instruct", "Qwen3-4B": "Qwen__Qwen3-4B", "Qwen3-8B": "Qwen__Qwen3-8B",
          "Gemma-4-E4B": "google__gemma-4-E4B-it", "Turkish-Llama-8B": "ytu-ce-cosmos__Turkish-Llama-8b-Instruct-v0.1"}
EXCLUDED = {"Mbpp/160", "Mbpp/166", "Mbpp/167"}
FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)
def extract_code(text):   # same as in the notebook
    text = text or ""
    blocks = [b for lang, b in FENCE.findall(text) if lang.lower() in ("", "python", "py", "python3")]
    if blocks:
        with_def = [b for b in blocks if re.search(r"^\s*(def|class|import|from)\s", b, re.M)]
        return max(with_def or blocks, key=len).strip("\n") + "\n"
    return text.strip("\n") + "\n"

def rescore(plus_path):
    os.environ["MBPP_OVERRIDE_PATH"] = os.path.abspath(plus_path)
    from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash
    from evalplus.evaluate import get_groundtruth, check_correctness
    from evalplus.eval import PASS, MBPP_OUTPUT_NOT_NONE_TASKS
    d = json.load(gzip.open(os.path.join(BASE, "prompts", "codemix_v5_revizyon.json.gz"), "rt", encoding="utf-8"))
    PR = pd.DataFrame(d["prompts"]); PR["task"] = PR.dataset + "/" + PR.task_id.astype(str)
    PR["key"] = [hashlib.sha1((t + "\x1f" + p).encode("utf-8")).hexdigest()[:16] for t, p in zip(PR.task, PR.prompt)]   # key of this run
    key = dict(zip(PR.id, PR.key))
    P = get_mbpp_plus(); ours = {str(t["task_id"]) for t in d["tasks"] if t["dataset"] == "mbpp"}
    use = {tid.split("/")[1]: tid for tid in P if tid.split("/")[1] in ours and tid not in EXCLUDED}
    ov = {use[k]: P[use[k]] for k in use}
    gt = get_groundtruth(ov, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)
    R = pd.read_csv(os.path.join(BASE, "results", "all_results_long.csv"), low_memory=False)
    R = R[(R.sys == "en") & (R.set == "main") & (R.dataset == "mbpp") & R.task_id.astype(str).isin(use)].copy()
    gen = {}
    for m, f in MODELS.items():
        gen[m] = {}
        for l in gzip.open(os.path.join(BASE, "results", "generations", "mbpp_no_asserts", f + "__sys-en.jsonl.gz"), "rt", encoding="utf-8"):
            r = json.loads(l); gen[m][r["key"]] = r["output"]
    cache = {}; base_l, plus_l = [], []
    for i, r in enumerate(R.itertuples()):
        tid = use[str(r.task_id)]; code = extract_code(gen[r.m][key[r.id]])
        h = (tid, hashlib.sha1(code.encode("utf-8")).hexdigest())
        if h not in cache:
            res = check_correctness("mbpp", 0, ov[tid], code, gt[tid], base_only=False, fast_check=True)
            b = res["base"][0] == PASS; cache[h] = (int(b), int(b and res["plus"][0] == PASS))
        base_l.append(cache[h][0]); plus_l.append(cache[h][1])
        if i % 1000 == 0: print(i, len(R), flush=True)
    R["base"] = base_l; R["plus"] = plus_l
    R[["m", "dataset", "task_id", "task", "id", "cond", "bin", "cmi", "k", "passed", "base", "plus"]].to_csv(OUT, index=False)
    print("wrote", OUT)

def summary():
    R = pd.read_csv(OUT)
    B = ["0–10", "10–20", "20–30", "30+"]
    def table(col):
        base = R[R.cond.isin(["EN", "TR"])].pivot_table(index=["m", "task"], columns="cond", values=col, aggfunc="first")
        cm = R[R.cond == "CM"]; rep = cm.sort_values([c for c in ("cmi", "k") if c in cm], kind="stable").groupby(["m", "task", "bin"]).tail(1).set_index(["m", "task", "bin"])[col].unstack("bin")
        return base.join(rep).reset_index()
    rng = np.random.default_rng(0)
    def ci(v, n=2000):
        v = np.asarray(v, float); bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
        return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    out = {}
    for col, name in [("passed", "original three assertions"), ("plus", "MBPP+ (base and extended tests)")]:
        J = table(col); out[col] = J; T = J.groupby("task")[["EN", "TR"]].mean()
        print("\n== %s | problems %d | EN %.1f | TR %.1f | EN-TR %.1f [%.1f, %.1f]" % ((name, len(T), 100 * T.EN.mean(), 100 * T.TR.mean()) + ci(T.EN - T.TR)))
        rows = []
        for b in B:
            x = J[J[b].notna()].groupby("task")[[b, "EN", "TR"]].mean(); v = (x[b] - x.TR).values; d, lo, hi = ci(v)
            rows.append(dict(range=b, problems=len(v), to_TR=round(d, 1), lo=round(lo, 1), hi=round(hi, 1), to_EN=round(ci(x[b] - x.EN)[0], 1), p=wilcoxon(v).pvalue if (v != 0).any() else 1.0))
        t = pd.DataFrame(rows); t["p_holm"] = multipletests(t.p, method="holm")[1]; print(t.round(3).to_string(index=False))
    A = out["passed"].groupby("task")[["EN", "TR"]].mean(); P = out["plus"].groupby("task")[["EN", "TR"]].mean()
    print("\nchange of the EN-TR difference (MBPP+ minus original): %.1f [%.1f, %.1f]" % ci((P.EN - P.TR) - (A.EN - A.TR)))
    for c in ["EN", "TR", "CM"]:
        s = R[(R.cond == c) & (R.passed == 1)]
        print("%s: %d answers pass the original tests; %.1f%% of them fail MBPP+" % (c, len(s), 100 * (1 - s.plus.mean())))

if __name__ == "__main__":
    if "--rescore" in sys.argv:
        rescore(sys.argv[sys.argv.index("--rescore") + 1])
    summary()
