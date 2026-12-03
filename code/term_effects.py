"""Effect of individual terms (Section IV-E). tier 1 in terim_sozlugu.csv = the 32 basic terms, tier 2 = the other technical terms;
order == "tier" is the standard switching order (basic terms first), order == "random" the random order.
Usage: python term_effects.py   (runs from any folder; writes steps.csv and term_effects.csv to the current folder)"""
import os
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import gzip,json,re,pandas as pd,numpy as np
from collections import Counter
D=json.load(gzip.open(os.path.join(BASE,'prompts','codemix_v5_revizyon.json.gz')))
dic=pd.read_csv(os.path.join(BASE,'prompts','terim_sozlugu.csv')); tier=dict(zip(dic.en_terim.str.lower(),dic.tier))
terms=sorted(tier,key=len,reverse=True)
P=pd.DataFrame(D['prompts']); P['task']=P.dataset+'/'+P.task_id.astype(str)
tok=lambda s: Counter(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü_]+(?:'[A-Za-zÇĞİÖŞÜçğıöşü]+)?",s))
rows=[]; bad=0
TR={r.task:r.prompt for r in P[P.cond=='TR'].itertuples()}
for (task,order),g in P[(P.cond=='CM')&P.apos].groupby(['task','order']):
    g=g.sort_values('k'); prev=TR[task]
    for r in g.itertuples():
        new=tok(r.prompt)-tok(prev); stems=[w.split("'")[0].lower() for w in new]
        # match dictionary term (multiword allowed)
        cand=[t for t in terms if all(p in stems for p in t.split())]
        term=cand[0] if cand else ' '.join(sorted(set(stems)))
        if not cand: bad+=1
        rows.append(dict(task=task,order=order,k=r.k,K=r.K,term=term,indict=bool(cand),id=r.id,cmi=r.cmi)); prev=r.prompt
S=pd.DataFrame(rows); print(len(S),'steps; unmatched',bad); print(S[~S.indict].term.value_counts().head(15))
S['tier']=S.term.map(tier)
S.to_csv('steps.csv',index=False)
print(S[S.order=='tier'].term.value_counts().head(40).to_string()); print(S[S.order=='tier'].groupby('tier').term.agg(['count','nunique']))
import pandas as pd,numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
S=pd.read_csv('steps.csv')
d=pd.read_csv(os.path.join(BASE,'results','all_results_long.csv'),low_memory=False); d=d[d.sys=='en']
tr=d[(d.set=='main')&(d.cond=='TR')].set_index(['m','task']).passed
def deltas(order,setname):
    cm=d[(d.cond=='CM')&(d.order==order)&(d.apos==True)&(d.set==setname)][['m','task','k','passed']]
    out=[]
    for (m,t),g in cm.groupby(['m','task']):
        g=g.sort_values('k'); prev=tr[(m,t)]
        for r in g.itertuples(): out.append((m,t,r.k,prev,r.passed)); prev=r.passed
    x=pd.DataFrame(out,columns=['m','task','k','prev','cur']); x['delta']=x.cur-x.prev
    return x.merge(S[S.order==order][['task','k','K','term','tier','indict']],on=['task','k'])
T=deltas('tier','main'); print(len(T), T.m.nunique()); T=T[T.indict]
rng=np.random.default_rng(0)
def summ(x,label,B=2000):
    pt=x.groupby('task').delta.mean()  # per task mean over models (and steps)
    v=pt.values; bs=[rng.choice(v,len(v)).mean() for _ in range(B)]
    try: p=wilcoxon(v).pvalue if (v!=0).any() else 1.0
    except Exception: p=np.nan
    return dict(term=label,problems=len(v),pairs=len(x),delta=100*x.delta.mean(),lo=100*np.percentile(bs,2.5),hi=100*np.percentile(bs,97.5),
        gain=100*((x.prev==0)&(x.cur==1)).sum()/max((x.prev==0).sum(),1),loss=100*((x.prev==1)&(x.cur==0)).sum()/max((x.prev==1).sum(),1),
        flip=100*(x.delta!=0).mean(),p=p,meank=x.k.mean())
rows=[summ(T,'ALL'),summ(T[T.tier==1],'tier1'),summ(T[T.tier==2],'tier2')]
cnt=T.groupby('term').task.nunique().sort_values(ascending=False)
big=cnt[cnt>=30].index
R=pd.DataFrame([summ(T[T.term==t],t) for t in big])
R['p_holm']=multipletests(R.p,method='holm')[1]
pd.set_option('display.width',250)
print(pd.DataFrame(rows).round(2).to_string()); print(R.sort_values('delta',ascending=False).round(2).to_string())
R.to_csv('term_effects.csv',index=False)
# first step vs later
T['pos']=np.where(T.k==1,'first','later'); print(pd.DataFrame([summ(T[T.pos==p],p) for p in ['first','later']]).round(2).to_string())
# random order check for 3B/7B
Rn=deltas('random','order'); Rn=Rn[Rn.m.isin(['Qwen2.5-3B','Qwen2.5-7B'])&Rn.indict]; print('random',len(Rn))
Tt=T[T.m.isin(Rn.m.unique())]
cmp=[]
for t in big:
    a=Tt[Tt.term==t]; b=Rn[Rn.term==t]
    if len(b): cmp.append(dict(term=t,tier_delta=100*a.delta.mean(),rand_delta=100*b.delta.mean(),tier_k=a.k.mean(),rand_k=b.k.mean(),n_t=a.task.nunique(),n_r=b.task.nunique()))
C=pd.DataFrame(cmp); print(C.round(2).to_string()); print('corr',C.tier_delta.corr(C.rand_delta), C.tier_delta.corr(C.rand_delta,method='spearman'))
# per-model consistency for top terms
pm=T[T.term.isin(big)].groupby(['term','m']).delta.mean().unstack()*100; print(pm.round(1).to_string())

import itertools
print('=========== Section IV-E summary')
print('share of steps in terms switched in >=30 problems: %.1f%%'%(100*T.term.isin(big).mean()))
pe=[pm[a].corr(pm[b]) for a,b in itertools.combinations(pm.columns,2)]; sp=[pm[a].corr(pm[b],method='spearman') for a,b in itertools.combinations(pm.columns,2)]
print('mean correlation of term effects between two models (%d pairs): Spearman %.2f, Pearson %.2f'%(len(pe),np.mean(sp),np.mean(pe)))
print('standard vs random order (Qwen2.5-3B, 7B): Pearson r = %.2f, Spearman = %.2f'%(C.tier_delta.corr(C.rand_delta),C.tier_delta.corr(C.rand_delta,method='spearman')))
gi={k:g for k,g in T.groupby('task')}; tk=T.task.unique(); bd=[]
for _ in range(2000):
    x=pd.concat([gi[k] for k in rng.choice(tk,len(tk))]); bd.append(100*(x[x.tier==2].delta.mean()-x[x.tier==1].delta.mean()))
print('other minus basic terms: %.2f [%.2f, %.2f]'%(100*(T[T.tier==2].delta.mean()-T[T.tier==1].delta.mean()),np.percentile(bd,2.5),np.percentile(bd,97.5)))
