from _paths import *  # noqa
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'DejaVu Sans'
S = [('Defects4J-Real', 'Defects4J'), ('Bears-Real', 'Bears'), ('BugSwarm-Real', 'BugSwarm')]
fig, ax = plt.subplots(2, 3, figsize=(12, 6.2), sharey='row')
bins = np.linspace(0, 1, 41)
for j, (k, lab) in enumerate(S):
    d = np.load(RES / f'dist_{k}.npz')
    for i, (pre, title) in enumerate([('sem', 'S_semantic = (cos + 1)/2'), ('mm', 'Sau Min-Max theo build')]):
        a, b = d[pre + '_same'], d[pre + '_diff']
        ax[i, j].hist(a, bins=bins, density=True, alpha=.65, color='#2a6fdb', label='Cùng nguyên nhân')
        ax[i, j].hist(b, bins=bins, density=True, alpha=.65, color='#e0663a', label='Khác nguyên nhân')
        ax[i, j].axvline(a.mean(), color='#2a6fdb', ls='--', lw=1); ax[i, j].axvline(b.mean(), color='#e0663a', ls='--', lw=1)
        ax[i, j].set_title(f'{lab}: {title}', fontsize=10)
        ax[i, j].spines[['top', 'right']].set_visible(False)
        if j == 0: ax[i, j].set_ylabel('Mật độ')
ax[0, 0].legend(frameon=False, fontsize=9)
for j in range(3): ax[1, j].set_xlabel('Điểm tương đồng của cặp failure')
fig.tight_layout(); fig.savefig(RES / 'hinh_phan_bo_semantic.png', dpi=200)
