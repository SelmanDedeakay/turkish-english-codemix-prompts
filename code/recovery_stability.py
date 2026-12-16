"""Table VIII (recovery and break rates) and the stability numbers in Section IV-D.
Usage: python recovery_stability.py   (runs from any folder; writes recovery.csv and stability.csv to the current folder)"""
import os
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import pandas as pd, numpy as np
d=pd.read_csv(os.path.join(BASE,'results','all_results_long.csv'),low_memory=False)
d=d[(d.sys=='en')]
main=d[(d.set=='main')]
print(main.groupby('m').size().to_dict(), main.order.value_counts().to_dict(), main.apos.value_counts().to_dict())
B=['0–10','10–20','20–30','30+']; MODELS=list(main.m.unique())
base=main[main.cond.isin(['EN','TR'])].pivot_table(index=['m','task'],columns='cond',values='passed',aggfunc='first')
cm=main[main.cond=='CM']
rep=cm.sort_values(['cmi','k'],kind='stable').groupby(['m','task','bin']).tail(1).set_index(['m','task','bin']).passed.unstack('bin')
J=base.join(rep)
rows=[]
for scope,g in [('ALL',J)]+[(m,J.loc[m]) for m in MODELS]:
    for b in B:
        x=g[g[b].notna()]
        gap=x[(x.EN==1)&(x.TR==0)]; trp=x[x.TR==1]; trf=x[x.TR==0]; both0=x[(x.EN==0)&(x.TR==0)]
        rows.append(dict(scope=scope,bin=b,n=len(x),n_gap=len(gap),recovered=int(gap[b].sum()),recovery=100*gap[b].mean(),
            n_trpass=len(trp),broken=int((1-trp[b]).sum()),breakrate=100*(1-trp[b]).mean(),
            n_trfail=len(trf),gained=int(trf[b].sum()),gainrate=100*trf[b].mean(),
            n_bothfail=len(both0),new=int(both0[b].sum()),
            flip=100*(x[b]!=x.TR).mean(), net=100*(x[b].mean()-x.TR.mean())))
R=pd.DataFrame(rows); pd.set_option('display.width',250)
print(R[R.scope=='ALL'].round(1).to_string())
print(R[R.scope!='ALL'].pivot(index='scope',columns='bin',values='recovery').round(1))
print(R[R.scope!='ALL'].pivot(index='scope',columns='bin',values='breakrate').round(1))
print(R[R.scope!='ALL'].pivot(index='scope',columns='bin',values='n_gap'))
# noise floor: EN vs EN_PARA, EN_PARA vs EN_BT, EN vs TR
ctl=d[d.set=='control'].pivot_table(index=['m','task'],columns='bin',values='passed',aggfunc='first')
K=base.join(ctl)
print('controls cols',ctl.columns.tolist(), len(K))
for a,b in [('EN','EN_PARA'),('EN_PARA','EN_BT'),('EN_BT','TR'),('EN','TR')]:
    x=K.dropna(subset=[a,b]); print(a,b,'flip %.1f'%(100*(x[a]!=x[b]).mean()),' a1b0 %.1f a0b1 %.1f'%(100*((x[a]==1)&(x[b]==0)).mean(),100*((x[a]==0)&(x[b]==1)).mean()), len(x))
# break rate reference: EN pass -> EN_PARA fail
x=K.dropna(subset=['EN_PARA']); print('EN pass -> PARA fail %.1f'%(100*(1-x[x.EN==1].EN_PARA).mean()), ' EN fail -> PARA pass %.1f'%(100*x[x.EN==0].EN_PARA.mean()))
# stability along ladder
lad=cm[(cm.order=='tier')&(cm.apos==True)].sort_values('k')
seqs=[]
for (m,t),g in lad.groupby(['m','task']):
    s=[int(base.loc[(m,t),'TR'])]+g.passed.astype(int).tolist()
    ch=sum(1 for i in range(1,len(s)) if s[i]!=s[i-1])
    seqs.append(dict(m=m,task=t,K=len(s)-1,changes=ch,first=s[0],last=s[-1],allpass=all(s),allfail=not any(s),EN=int(base.loc[(m,t),'EN']),steps=len(s)-1))
S=pd.DataFrame(seqs)
def summ(g):
    return pd.Series(dict(n=len(g),always_pass=100*g.allpass.mean(),always_fail=100*g.allfail.mean(),stable=100*(g.changes==0).mean(),one_change=100*(g.changes==1).mean(),multi=100*(g.changes>=2).mean(),
        up_once=100*((g.changes==1)&(g.first==0)).mean(),down_once=100*((g.changes==1)&(g['first']==1)).mean(),flip_per_step=100*g.changes.sum()/g.steps.sum(),meanK=g.K.mean()))
print(pd.concat([S.groupby('m').apply(summ),summ(S).to_frame('ALL').T]).round(1).to_string())
print(S.groupby('dataset' if 'dataset' in S else S.task.str.split('/').str[0]).apply(summ).round(1).to_string())
R.to_csv('recovery.csv',index=False); S.to_csv('stability.csv',index=False)
print('=========== CI')
rng=np.random.default_rng(0)
JJ=J.join(ctl).reset_index()
tasks=JJ.task.unique(); gi={t:g for t,g in JJ.groupby('task')}
def stats(x):
    o={}
    for b in B:
        y=x[x[b].notna()]
        gap=y[(y.EN==1)&(y.TR==0)]; trp=y[y.TR==1]; bf=y[(y.EN==0)&(y.TR==0)]
        o[('rec',b)]=100*gap[b].mean(); o[('brk',b)]=100*(1-trp[b]).mean(); o[('new',b)]=100*bf[b].mean()
        o[('recBT',b)]=100*gap.EN_BT.mean()
    return o
pt=stats(JJ); bs=[]
for i in range(2000):
    samp=pd.concat([gi[t] for t in rng.choice(tasks,len(tasks))]); bs.append(stats(samp))
bs=pd.DataFrame(bs)
for k,v in pt.items(): print(k,'%.1f [%.1f, %.1f]'%(v,bs[k].quantile(.025),bs[k].quantile(.975)))
# stability CI
Sg={t:g for t,g in S.groupby('task')}; st=S.task.unique(); bb=[]
f=lambda g: (100*(g.changes==0).mean(),100*((g.changes==1)&(g['first']==0)).mean(),100*((g.changes==1)&(g['first']==1)).mean(),100*(g.changes>=2).mean(),100*g.changes.sum()/g.steps.sum())
for i in range(2000): bb.append(f(pd.concat([Sg[t] for t in rng.choice(st,len(st))])))
bb=np.array(bb); print('stab',np.round(f(S),1),np.round(np.percentile(bb,2.5,axis=0),1),np.round(np.percentile(bb,97.5,axis=0),1))
print(S.task.nunique(), len(S), S.steps.sum())
x=K.dropna(subset=['EN_PARA']).reset_index()
print('EN-PARA flip by model'); print((100*(x.EN!=x.EN_PARA).groupby(x.m).mean()).round(1).to_dict())

print('=========== 235 problems with a version in all four ranges (Section IV-D)')
full=J.dropna(subset=B).reset_index()
def rr(x):
    g=x[(x.EN==1)&(x.TR==0)]; p=x[x.TR==1]
    return [100*g[b].mean() for b in B],[100*(1-p[b]).mean() for b in B]
rec,brk=rr(full); print('problems',full.task.nunique(),'recovery',np.round(rec,1),'break',np.round(brk,1))
fg={t:g for t,g in full.groupby('task')}; ft=full.task.unique(); bd=[]
for i in range(2000):
    r,_=rr(pd.concat([fg[t] for t in rng.choice(ft,len(ft))])); bd.append(r[3]-r[0])
print('recovery 30+ minus 0-10: %.1f [%.1f, %.1f]'%(rec[3]-rec[0],np.percentile(bd,2.5),np.percentile(bd,97.5)))

print('=========== Rewording baseline for Table VIII: EN-PARA against the original EN prompt (model-problem pairs)')
rng3 = np.random.default_rng(0)
KK = J.join(ctl).reset_index().dropna(subset=['EN_PARA'])
kg = {t: g for t, g in KK.groupby('task')}; kt = KK.task.unique()
def null(x):
    f = x[x.EN == 0]; s_ = x[x.EN == 1]
    return 100 * f.EN_PARA.mean(), 100 * (1 - s_.EN_PARA).mean()
pt = null(KK); bb = np.array([null(pd.concat([kg[t] for t in rng3.choice(kt, len(kt))])) for _ in range(2000)])
f = KK[KK.EN == 0]; s_ = KK[KK.EN == 1]
print('not solved with EN, solved with EN-PARA: %d/%d = %.1f [%.1f, %.1f]' % (f.EN_PARA.sum(), len(f), pt[0], *np.percentile(bb[:, 0], [2.5, 97.5])))
print('solved with EN, not solved with EN-PARA: %d/%d = %.1f [%.1f, %.1f]' % ((1 - s_.EN_PARA).sum(), len(s_), pt[1], *np.percentile(bb[:, 1], [2.5, 97.5])))

print('=========== Same pairs (Section IV-D): outcome changes TR -> mixed vs. EN -> EN-PARA, and EN-BT on the pairs solved only in EN')
rng4 = np.random.default_rng(0)
for b in B:
    x = JJ.dropna(subset=[b, 'EN_PARA', 'EN_BT'])
    g4 = {t: gg for t, gg in x.groupby('task')}; t4 = x.task.unique()
    def st(y):
        gap = y[(y.EN == 1) & (y.TR == 0)]
        return [100 * (y.TR != y[b]).mean(), 100 * (y.EN != y.EN_PARA).mean(), 100 * ((y.TR != y[b]).mean() - (y.EN != y.EN_PARA).mean()),
                100 * gap[b].mean(), 100 * gap.EN_BT.mean()]
    pt = st(x); bs = np.array([st(pd.concat([g4[t] for t in rng4.choice(t4, len(t4))])) for _ in range(2000)])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    names = ['changed TR->mixed', 'changed EN->EN-PARA', 'difference', 'gap pairs solved by mixed', 'gap pairs solved by EN-BT']
    print(b, 'pairs', len(x), '; '.join('%s %.1f [%.1f, %.1f]' % (n, pt[i], lo[i], hi[i]) for i, n in enumerate(names)))
