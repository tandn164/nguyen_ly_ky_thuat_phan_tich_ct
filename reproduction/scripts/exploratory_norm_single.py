"""Phân tích thăm dò (tiểu luận mục 5.6, bài báo Sec. VIII), chạy trên CPU bằng bộ đệm LLM có sẵn.
Cách chạy từ gốc kho: python reproduction/scripts/exploratory_norm_single.py <qwen|gptoss|deepseek|qwen3coder> <norm|single>
norm  : so Min-Max với z-score+sigmoid, tanh, hạng, All-but-the-Top (Bảng 17)
single: build con một lỗi tách từ 450 build test (Bảng 16)
"""
from _paths import *  # noqa
import sys, json, time, ast, numpy as np, copy
import run_rqs_clean as R
from scipy.stats import rankdata
tag=sys.argv[1]; what=sys.argv[2]
builds=json.load(open(FULL465))
cache=json.load(open(CACHE/f'llm_cache_{tag}.json'))
OUT=RES/'exploratory'; OUT.mkdir(exist_ok=True)
test=[b for b in builds if b['split']=='test']
CAP=[]
_orig=R.raw_cosine_matrix
def cap(texts, emb):
    CAP.append(list(texts)); return _orig(texts, emb)
R.raw_cosine_matrix=cap
MMO=dict(weights=R.CODE_DEFAULT,use_sem=True,hyp_mode='llm',disagreement_penalty=0.2)
CFG={'NoLLM':dict(weights=R.CODE_DEFAULT,use_sem=False,hyp_mode='none'),
     'Default':dict(MMO,sem_cal='none'),
     'MinMaxOnly':dict(MMO,sem_cal='minmax'),
     'Calibrated':dict(weights=R.STATIC_BALANCED,use_sem=True,hyp_mode='llm',sem_cal='minmax',disagreement_penalty=0.1)}
def add_variants(prep, sigs_list, emb):
    E=None
    # global stats for ABTT over all signature embeddings used in test
    allsig=sorted({s for sl in sigs_list for s in sl if s in emb})
    M=np.array([emb[s] for s in allsig],dtype=np.float64); mu=M.mean(0); C=M-mu
    U,S,Vt=np.linalg.svd(C,full_matrices=False); D=Vt[:1]
    def abtt(v):
        v=np.asarray(v,float)-mu; v=v-(v@D.T)@D; return v
    dim=len(next(iter(emb.values())))
    for it,sl in zip(prep,sigs_list):
        s=it['s_sem']['none']; cos=2*s-1; n=cos.shape[0]; mask=~np.eye(n,dtype=bool)
        out={}
        if n>1:
            x=cos[mask]; m,sd=x.mean(),x.std()
            z=(cos-m)/sd if sd>1e-9 else np.zeros_like(cos)
            out['zsig']=1/(1+np.exp(-z))
            out['tanh']=0.5*(np.tanh(0.01*z)+1)
            r=np.zeros_like(cos); r[mask]=(rankdata(x)-1)/max(len(x)-1,1); out['rank']=r
            V=np.array([abtt(emb.get(t,[0.0]*dim)) for t in sl]); nv=np.linalg.norm(V,axis=1,keepdims=True); nv[nv==0]=1
            ca=np.clip((V/nv)@(V/nv).T,-1,1); np.fill_diagonal(ca,1)
            out['abtt']=(ca+1)/2
            lo,hi=ca[mask].min(),ca[mask].max(); out['abtt_minmax']=np.clip((ca-lo)/(hi-lo),0,1) if hi-lo>1e-6 else np.clip(ca,0,1)
        else:
            for k in ['zsig','tanh','rank','abtt','abtt_minmax']: out[k]=np.ones_like(cos)
        for k,v in out.items():
            v=v.copy(); np.fill_diagonal(v,1.0); it['s_sem'][k]=v
t0=time.time()
if what=='norm':
    prep=R.precompute_builds(test,cache); sigs=CAP[:]
    add_variants(prep,sigs,cache['embeddings'])
    res={}
    for k in ['none','minmax','zsig','tanh','rank','abtt','abtt_minmax']:
        rows,s=R.eval_set(prep,**dict(MMO,sem_cal=k)); res[k]={'ari':s['ari'],'by':{x:s[x] for x in ['Defects4J-Real','Bears-Real','BugSwarm-Real']},'per':[r['ari'] for r in rows],'ids':[r['build_id'] for r in rows]}
    rows,s=R.eval_set(prep,**CFG['NoLLM']); res['NoLLM']={'ari':s['ari'],'per':[r['ari'] for r in rows]}
    json.dump(res,open(OUT/f'norm_{tag}.json','w'))
    print(tag,{k:round(v['ari'],4) for k,v in res.items()}, round(time.time()-t0))
elif what=='single':
    subs=[]
    for b in test:
        bugs={}
        for f in b['failures']: bugs.setdefault(f['ground_truth_bug'],[]).append(f)
        for bug,fs in bugs.items():
            gt=fs[0]['ground_truth']; gt=ast.literal_eval(gt) if isinstance(gt,str) else gt
            cf=list(gt.get('changed_files') or [])
            diffs=b['combined_file_diffs']; diffs=ast.literal_eval(diffs) if isinstance(diffs,str) else diffs
            ccf=b['combined_changed_files']; ccf=ast.literal_eval(ccf) if isinstance(ccf,str) else ccf
            nb={'build_id':b['build_id'],'source':b['source'],'split':'test','num_failures':len(fs),
                'combined_changed_files':cf if cf else ccf,'combined_file_diffs':{k:v for k,v in diffs.items() if k in cf} if cf else diffs,
                'failures':fs,'_bug':bug}
            subs.append(nb)
    prep=R.precompute_builds(subs,cache)
    res={}
    for name,cfg in CFG.items():
        out=[]
        for it,sb in zip(prep,subs):
            n=it['num_failures']
            if n<=1 or it['short_circuit']:
                k=1
            else:
                m,lat=R.run_build(it,**cfg)
                k=None
                # recompute predicted cluster count via metrics: compute again with pred labels
                k=m.get('num_pred_clusters')
            out.append({'src':sb['source'],'n':n,'k':k,'sc':it['short_circuit']})
        res[name]=out
    json.dump(res,open(OUT/f'single_{tag}.json','w'))
    for name,out in res.items():
        multi=[o for o in out if o['n']>1]
        ok=sum(1 for o in multi if o['k']==1)
        print(tag,name,'subbuilds',len(out),'n>1',len(multi),'kept_one',ok, f"{ok/len(multi):.3f}", 'mean_k',round(np.mean([o['k'] for o in multi]),2), 'shortcircuit',sum(o['sc'] for o in multi))
    print(round(time.time()-t0))
