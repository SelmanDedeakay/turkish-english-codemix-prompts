"""Turkish rewording control (TR-PARA, run 7): rewording a Turkish prompt in Turkish vs. switching its terms to English.

Usage: python code/tr_para.py
Reads results/controls/run7_results_long.csv.gz (EN, TR, EN-PARA, EN-BT and TR-PARA, ten models, one run)
and results/all_results_long.csv (main experiment). Problem-level bootstrap, 2,000 resamples, seed 0.
"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
N = pd.read_csv(os.path.join(RES, 'controls', 'run7_results_long.csv.gz')); N = N[N.cond.isin(['TR', 'TR_PARA'])]
O = pd.read_csv(os.path.join(RES, 'all_results_long.csv')); O = O[(O.sys == 'en') & (O.set == 'main')]
rng = np.random.default_rng(0)
def boot(df, f, B=2000):
    """df has a 'task' column; f(df) -> statistic; resample problems."""
    df = df.reset_index(drop=True); idx = list(df.groupby('task').indices.values()); est = f(df); bs = []
    for _ in range(B):
        bs.append(f(df.iloc[np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
ci = lambda t: f'{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]'

new = N.pivot_table(index=['model', 'task'], columns='cond', values='passed', aggfunc='first').reset_index().rename(columns={'TR': 'TRnew', 'TR_PARA': 'PARA'})
old = O[O.cond.isin(['EN', 'TR'])].pivot_table(index=['model', 'task'], columns='cond', values='passed', aggfunc='first').reset_index()
P = new.merge(old, on=['model', 'task']); assert len(P) == 6640, len(P)
P['m'] = P.model.str.split('/').str[-1]
print('\n== 1. Replication: TR in run 7 vs. TR in the main experiment')
print('same outcome: %.1f%% of 6,640 model-problem pairs; by model %.1f%% to %.1f%%' % (100 * (P.TRnew == P.TR).mean(), 100 * P.groupby('m').apply(lambda d: (d.TRnew == d.TR).mean()).min(), 100 * P.groupby('m').apply(lambda d: (d.TRnew == d.TR).mean()).max()))
print('pass@1 TR main %.1f | TR run 7 %.1f | TR-PARA %.1f' % (100 * P.TR.mean(), 100 * P.TRnew.mean(), 100 * P.PARA.mean()))

print('\n== 2. TR-PARA minus TR (same run), pp')
d = lambda x: 100 * (x.PARA.mean() - x.TRnew.mean())
print('all problems', ci(boot(P, d)))
for ds in ('mbpp', 'humaneval'): print(' ', ds, ci(boot(P[P.task.str.startswith(ds)], d)))
pm = P.groupby('m').apply(lambda x: pd.Series(dict(TR=100 * x.TRnew.mean(), TR_PARA=100 * x.PARA.mean(), diff=d(x), changed=100 * (x.TRnew != x.PARA).mean()))).round(1); print(pm.to_string())

print('\n== 3. How often does the outcome change? (model-problem pairs, %)')
print('TR -> TR-PARA (same run)        ', ci(boot(P, lambda x: 100 * (x.TRnew != x.PARA).mean())))
print('TR main -> TR run 7 (same prompt)', ci(boot(P, lambda x: 100 * (x.TRnew != x.TR).mean())))
cm = O[O.cond == 'CM'].sort_values(['cmi', 'k'], kind='stable').groupby(['model', 'task', 'bin']).tail(1)   # highest CMI in the range, as in recovery_stability.py
for b, g in cm.groupby('bin'):
    X = g[['model', 'task', 'passed']].rename(columns={'passed': 'MIX'}).merge(P, on=['model', 'task'])
    a = boot(X, lambda x: 100 * (x.MIX != x.TR).mean()); p_ = boot(X, lambda x: 100 * (x.PARA != x.TRnew).mean())
    df = boot(X, lambda x: 100 * ((x.MIX != x.TR).mean() - (x.PARA != x.TRnew).mean()))
    net = boot(X, lambda x: 100 * ((x.MIX.mean() - x.TR.mean()) - (x.PARA.mean() - x.TRnew.mean())))
    gap = X[(X.EN == 1) & (X.TR == 0)]; sol = X[X.TR == 1]
    print(f'{b:6s} pairs {len(X)} | changed TR->mixed {ci(a)}; TR->TR-PARA {ci(p_)}; difference {ci(df)}')
    print(f'       gain over TR: mixed {100*(X.MIX.mean()-X.TR.mean()):.1f}, TR-PARA {100*(X.PARA.mean()-X.TRnew.mean()):.1f}; mixed minus TR-PARA {ci(net)}')
    print(f'       pairs solved only in EN ({len(gap)}): solved with mixed {ci(boot(gap, lambda x: 100*x.MIX.mean()))}; with TR-PARA {ci(boot(gap, lambda x: 100*x.PARA.mean()))}; with TR again (run 7) {ci(boot(gap, lambda x: 100*x.TRnew.mean()))}')
    print(f'       pairs solved in TR ({len(sol)}): broken by mixed {ci(boot(sol, lambda x: 100*(1-x.MIX.mean())))}; by TR-PARA {ci(boot(sol, lambda x: 100*(1-x.PARA.mean())))}; by TR again (run 7) {ci(boot(sol, lambda x: 100*(1-x.TRnew.mean())))}')

print('\n== 4. Same analysis within run 7 only (pairs defined with the TR answers of run 7)')
gap = P[(P.EN == 1) & (P.TRnew == 0)]; sol = P[P.TRnew == 1]
print(f'pairs solved in EN (main) but not in TR (run 7): {len(gap)}; solved with TR-PARA {ci(boot(gap, lambda x: 100*x.PARA.mean()))}')
print(f'pairs solved in TR (run 7): {len(sol)}; not solved with TR-PARA {ci(boot(sol, lambda x: 100*(1-x.PARA.mean())))}')

