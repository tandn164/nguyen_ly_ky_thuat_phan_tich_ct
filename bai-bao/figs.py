import csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8})
# Sinh 3 hình của bài báo. Chạy từ gốc kho sau reproduction/run_all.sh: python bai-bao/figs.py
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'reproduction'/'results'; FIG=ROOT/'bai-bao'/'fig'; FIG.mkdir(exist_ok=True)
K=str(RES/'kaggle')+'/'
M=[('qwen','Qwen2.5-Coder-7B'),('gptoss','gpt-oss-20b'),('deepseek','DeepSeek-V2-Lite'),('qwen3coder','Qwen3-Coder-30B')]
S={}
for t,_ in M:
    for r in csv.DictReader(open(K+f'{t}_summary.csv')): S[(t,r['method'])]=r
v2={r['model']:round(r['v2'],4) for r in json.load(open(RES/'exploratory'/'selv2_same_branch.json'))}  # .7199/.7231/.7420/.7285
cfg=[('HyTri+LLM (Default)','Default'),('Ablation: Default + Min-Max only','MM only'),('HyTri+LLM (Calibrated)','Calibr.'),('HyTri-Selective (Proposed)','Selective'),('v2','Sel. v2')]
cols=['#4C72B0','#DD8452','#55A868','#C44E52']
fig,ax=plt.subplots(figsize=(3.5,2.1))
x=np.arange(len(cfg)); w=0.2
for i,(t,n) in enumerate(M):
    vals=[v2[t] if c=='v2' else float(S[(t,c)]['ari']) for c,_ in cfg]
    ax.bar(x+(i-1.5)*w,vals,w,label=n,color=cols[i])
ax.axhline(0.7044,ls='--',color='k',lw=0.8,label='HyTri-NoLLM')
ax.axhline(0.6174,ls=':',color='grey',lw=0.8,label='BuildSheriff')
ax.set_xticks(x); ax.set_xticklabels([n for _,n in cfg],fontsize=7); ax.set_ylim(0.60,0.79); ax.set_ylabel('Mean ARI (450 builds)')
ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=5.5,ncol=3,frameon=False,loc='upper center',columnspacing=0.8,handlelength=1.4)
fig.tight_layout(); fig.savefig(FIG/'ari.pdf')
# distribution
fig,ax=plt.subplots(2,3,figsize=(7.1,2.9),sharey='row')
bins=np.linspace(0,1,41)
for j,(k,lab) in enumerate([('Defects4J-Real','Defects4J'),('Bears-Real','Bears'),('BugSwarm-Real','BugSwarm')]):
    d=np.load(RES/f'dist_{k}.npz')  # sinh bởi reproduction/scripts/rerun_3b.py
    for i,(pre,tt) in enumerate([('sem','raw (cos+1)/2'),('mm','after per-build Min-Max')]):
        a,b=d[pre+'_same'],d[pre+'_diff']
        ax[i,j].hist(a,bins=bins,density=True,alpha=.65,color='#2a6fdb',label='same root cause')
        ax[i,j].hist(b,bins=bins,density=True,alpha=.65,color='#e0663a',label='different root cause')
        ax[i,j].axvline(a.mean(),color='#2a6fdb',ls='--',lw=.8); ax[i,j].axvline(b.mean(),color='#e0663a',ls='--',lw=.8)
        ax[i,j].set_title(f'{lab}: {tt}',fontsize=8); ax[i,j].spines[['top','right']].set_visible(False)
        if j==0: ax[i,j].set_ylabel('density')
ax[0,0].legend(frameon=False,fontsize=6.5)
for j in range(3): ax[1,j].set_xlabel('pairwise S_semantic',fontsize=7)
fig.tight_layout(); fig.savefig(FIG/'dist.pdf')
# cost-quality
fig,ax=plt.subplots(figsize=(3.5,3.0))
mk={'HyTri+LLM (Default)':'v','HyTri+LLM (Calibrated)':'o','HyTri-Selective (Proposed)':'s','Ablation: Default + Min-Max only':'D'}
for i,(t,n) in enumerate(M):
    for c,m in mk.items():
        r=S[(t,c)]; ax.scatter(float(r['mean_latency_sec']),float(r['ari']),marker=m,color=cols[i],s=16)
    ax.scatter(float(S[(t,'HyTri-Selective (Proposed)')]['mean_latency_sec']),v2[t],marker='*',color=cols[i],s=45,edgecolor='k',lw=.4)
ax.scatter(0.073,0.7044,marker='X',color='k',s=25)
ax.annotate('NoLLM',(0.073,0.7044),xytext=(2,0.697),fontsize=6.5)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker=m,ls='',color='grey',label=l) for m,l in [('v','Default'),('D','Min-Max only'),('o','Calibrated'),('s','Selective'),('*','Selective v2'),('X','NoLLM')]]
h+= [Line2D([],[],marker='o',ls='',color=cols[i],label=n) for i,(_,n) in enumerate(M)]
ax.legend(handles=h,fontsize=5.5,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.25),columnspacing=0.8)
ax.set_xlabel('Mean latency (s/build)'); ax.set_ylabel('Mean ARI'); ax.set_ylim(0.66,0.755)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(FIG/'cost.pdf')
print('ok')
