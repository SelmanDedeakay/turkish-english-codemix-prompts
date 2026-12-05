"""Builds mixed prompts from the marked translations (prompts/translations_annotated). build() returns, for every problem, the switchable term slots;
render(info, S) gives the prompt with the slots in S switched to English. Used to create the random orders random2 and random3 of run 4."""
import re, gzip, json, ast, glob, csv, os
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','prompts')
SLOT=re.compile(r'\{([^{}|]+)\|([^{}]+)\}')
PROT=re.compile(r'\{=([^{}]+)\}')
def load_ann():
    ann={}
    for f in sorted(glob.glob(P+'/translations_annotated/he_*.txt')):
        cur=None
        for l in open(f,encoding='utf-8'):
            l=l.rstrip('\n')
            if l.startswith('### '): cur=('humaneval',str(int(float(l[4:].strip())))); ann[cur]={}
            elif re.match(r'^\d+\| ',l): i,txt=l.split('| ',1); ann[cur][int(i)]=txt
    for f in sorted(glob.glob(P+'/translations_annotated/mbpp_*.tsv')):
        for l in open(f,encoding='utf-8'):
            l=l.rstrip('\n')
            if not l.strip(): continue
            tid,txt=l.split('\t',1); ann[('mbpp',tid)]={0:txt}
    return ann
def parse(txt):
    txt=PROT.sub(lambda m:m.group(1),txt)
    segs=[];pos=0
    for m in SLOT.finditer(txt):
        segs.append(('L',txt[pos:m.start()])); segs.append(('S',m.group(1),m.group(2))); pos=m.end()
    segs.append(('L',txt[pos:])); return segs
def align(segs,tr,mx):
    # check TR reconstruct
    trr=''.join(s[1] for s in segs)
    if trr!=tr: return None,'trmismatch'
    rx=''.join(re.escape(s[1]) if s[0]=='L' else '((?i:'+re.escape(s[2].split('+')[0].strip())+').*?)' for s in segs)
    m=re.fullmatch(rx,mx,flags=re.S)
    if not m: return None,'mxnomatch'
    return list(m.groups()),'ok'
EXTRA={('humaneval','38'):['Üçer {karakterlik|character+lIk} {grupları|group+lArI} döngüsel olarak kaydırarak {kodlanmış|encode+ edilmiş} {karakter dizisini|string+(y)I} {döndürür|return+ eder}.'],
       ('humaneval','50'):['Her {karakteri|character+(y)I} {alfabede|alphabet+DA} 5 {kaydırarak|shift+ ederek} {kodlanmış|encode+ edilmiş} {karakter dizisini|string+(y)I} {döndürür|return+ eder}.']}
def tiers():
    t={}
    for r in csv.DictReader(open(P+'/terim_sozlugu.csv',encoding='utf-8-sig')): t[r['en_terim'].strip().lower()]=int(r['tier'])
    return t
def build(data_path=os.path.join(P,'codemix_v5_revizyon.json.gz')):
    d=json.load(gzip.open(data_path)); ann=load_ann(); out={}; errs=[]
    for t in d['tasks']:
        key=(t['dataset'],str(t['task_id']))
        tr=ast.literal_eval(t['tr_lines']) if isinstance(t['tr_lines'],str) else t['tr_lines']
        mx=ast.literal_eval(t['mx_lines']) if isinstance(t['mx_lines'],str) else t['mx_lines']
        lines={};slots=[]
        A={}
        for a in list(ann.get(key,{}).values())+EXTRA.get(key,[]):
            A.setdefault(''.join(x[1] for x in parse(a)),a)
        for i,txt in enumerate(tr):
            a=A.get(txt)
            if a is None:
                if txt==mx[i]: lines[i]=[('L',txt)]; continue
                import difflib
                ta=re.findall(r'\S+|\s+',txt); tb_=re.findall(r'\S+|\s+',mx[i])
                sm=difflib.SequenceMatcher(None,ta,tb_,autojunk=False); nl=[]
                for op,a1,a2,b1,b2 in sm.get_opcodes():
                    if op=='equal': nl.append(('L',''.join(ta[a1:a2])))
                    else:
                        sid=len(slots); slots.append(dict(sid=sid,line=i,tr=''.join(ta[a1:a2]),en=''.join(tb_[b1:b2]),term=''.join(tb_[b1:b2]).split()[0].split("'")[0],auto=True)); nl.append(('S',sid))
                lines[i]=nl; continue
            segs=parse(a); reals,st=align(segs,txt,mx[i])
            if reals is None: errs.append((key,i,st)); lines[i]=None; continue
            j=0;nl=[]
            for s in segs:
                if s[0]=='L': nl.append(s)
                else:
                    sid=len(slots); en=s[2].split('+')[0].strip()
                    slots.append(dict(sid=sid,line=i,tr=s[1],en=reals[j],term=en)); nl.append(('S',sid)); j+=1
            lines[i]=nl
        out[key]=dict(task=t,lines=lines,slots=slots,ntr=len(tr))
    return d,out,errs
def render(info,S):
    t=info['task'];txt=t['tpl'];L=[]
    for i in range(info['ntr']):
        segs=info['lines'][i]
        s=''.join(x[1] if x[0]=='L' else (info['slots'][x[1]]['en'] if x[1] in S else info['slots'][x[1]]['tr']) for x in segs)
        L.append(s); txt=txt.replace('⟦%d⟧'%i,s)
    return txt,L
