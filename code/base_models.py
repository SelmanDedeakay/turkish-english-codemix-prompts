"""Base models (Bilge-9B-base, Qwen3-8B-Base) with completion prompts: run 5 (no penalty) and run 6 (repetition penalty 1.1).

Usage: python code/base_models.py   (reads results/base_models/run5_results_long.csv.gz and run6_results_long.csv.gz)
Paired problem-level bootstrap (2,000 resamples, seed 0); CMI slope with problem fixed effects and a problem-cluster bootstrap (1,000 resamples).
"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results', 'base_models')

def fmt(v): return ('+' if v > 0.05 else ('−' if v < -0.05 else '')) + f'{abs(v):.1f}'
def boot(x, rng, B=2000):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean() * 100, np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100
def ci(t): return f'{fmt(t[0])} [{fmt(t[1])}, {fmt(t[2])}]'

def analyse(path, label):
    D = pd.read_csv(path)
    print(f'\n=== {label}')
    for m, g in D.groupby('m'):
        rng = np.random.default_rng(0)
        p = lambda c: g[g.cond == c].drop_duplicates('task').set_index('task').passed
        EN, TR = p('EN'), p('TR'); mn = g[g.set == 'main']
        print(f'{m}: EN {EN.mean()*100:.1f}  TR {TR.mean()*100:.1f}  '
              f'answers at token limit (main prompts) {mn.truncated.mean()*100:.1f}%')
        print('  EN − TR', ci(boot(EN - TR.reindex(EN.index), rng)))
        cm = mn[mn.cond == 'CM'].sort_values(['cmi', 'k'], ascending=[False, True], kind='stable').drop_duplicates(['task', 'bin'])
        for b, gb in cm.groupby('bin'):
            s = gb.set_index('task').passed
            print(f'  {b:6s} n={len(s):3d}  to TR {ci(boot(s - TR.reindex(s.index), rng))}  to EN {ci(boot(s - EN.reindex(s.index), rng))}')
        a = mn[mn.cond == 'CM']; x = a.cmi / 10; y = a.passed.astype(float)
        X = (x - x.groupby(a.task).transform('mean')).values; Y = (y - y.groupby(a.task).transform('mean')).values
        t = a.task.values; T = np.unique(t); idx = {k: np.where(t == k)[0] for k in T}; bs = []
        for _ in range(1000):
            s = np.concatenate([idx[k] for k in rng.choice(T, len(T))]); bs.append((X[s] * Y[s]).sum() / (X[s] ** 2).sum())
        print('  CMI slope (pp per 10 CMI)', ci(((X * Y).sum() / (X * X).sum() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100)))
        ok = g[(g.set == 'main') & g.cond.isin(['EN', 'TR'])].groupby('task').truncated.any(); ok = ok[~ok].index
        print(f'  EN − TR without problems whose EN or TR answer reached the limit (n={len(ok)}):', ci(boot((EN.reindex(ok) - TR.reindex(ok)).values, rng)))

analyse(os.path.join(RES, 'run5_results_long.csv.gz'), 'Run 5: greedy, no repetition penalty (reported)')
analyse(os.path.join(RES, 'run6_results_long.csv.gz'), 'Run 6: greedy, repetition penalty 1.1 (sensitivity)')
