"""Selective v2 so với luôn gọi LLM cùng nhánh (tiểu luận Bảng 13b, bài báo Table V).
Chạy từ gốc kho: python reproduction/scripts/selective_v2_same_branch.py
Holm tính trên các phép kiểm khác nhau (với Qwen2.5 và gpt-oss, nhánh gọi trùng Calibrated nên chỉ tính một lần)."""
from _paths import *  # noqa
import pandas as pd, numpy as np, json
from scipy.stats import wilcoxon
R=str(KAGGLE)+'/'
br={'qwen':'HyTri+LLM (Calibrated)','gptoss':'HyTri+LLM (Calibrated)','deepseek':'Ablation: Default + Min-Max only','qwen3coder':'Ablation: Default + Min-Max only'}
def rb(a,b):
    d=a-b; d=d[np.abs(d)>1e-12]
    from scipy.stats import rankdata
    r=rankdata(np.abs(d)); return (r[d>0].sum()-r[d<0].sum())/r.sum() if len(d) else 0
rows=[];ps=[]
for m in br:
    d=pd.read_csv(R+f'{m}_per_build.csv')
    P=d.pivot(index='build_id',columns='method',values='ari'); L=d.pivot(index='build_id',columns='method',values='latency_sec')
    gate=(L['HyTri-Selective (Proposed)']>1.0).values
    v2=np.where(gate,P[br[m]],P['HyTri-NoLLM'])
    lat_v2=np.where(gate,L[br[m]],L['HyTri-NoLLM']).mean()
    for name,col in [('same',br[m]),('cal','HyTri+LLM (Calibrated)')]:
        ref=P[col].values; dd=v2-ref; w=int((dd>1e-12).sum()); l=int((dd<-1e-12).sum()); t=len(dd)-w-l
        p=wilcoxon(v2,ref).pvalue if (w+l)>0 else 1.0
        if name=='cal' and col==br[m]: continue
        rows.append(dict(model=m,ref=name,branch=br[m],gate=int(gate.sum()),v2=v2.mean(),refari=ref.mean(),d=dd.mean(),w=w,t=t,l=l,p=p,rb=rb(v2,ref),lat_v2=lat_v2,lat_ref=L[col].mean()))
        ps.append(p)
o=np.argsort(ps); k=len(ps); run=0
for i,j in enumerate(o):
    run=max(run,min(1,(k-i)*ps[j])); rows[j]['holm']=run
for r in rows: print(f"{r['model']:10s} {r['ref']:4s} v2={r['v2']:.4f} ref={r['refari']:.4f} d={r['d']:+.4f} {r['w']}/{r['t']}/{r['l']} p={r['p']:.2g} holm={r['holm']:.2g} rb={r['rb']:+.2f} lat {r['lat_v2']:.2f}/{r['lat_ref']:.2f}")
(RES/'exploratory').mkdir(exist_ok=True)
json.dump(rows,open(RES/'exploratory'/'selv2_same_branch.json','w'),indent=1)
