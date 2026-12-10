# Diversity figure (AI-generated, Claude, 2026-12-01). Data: notes/fvb_full/review_all_arms/B_diversity.md (dev131, xy-normalised voxel IoU, greedy clusters at IoU>=.8).
import sys, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
from PIL import Image
OUT = sys.argv[1]
arms = ['GT', 'SFT', 'ep2', 'ep4', 'FVB', 'fill-bal', 'stab-h2', 'RFT-nd v3_hi']
clus = [50, 41, 37, 30, 35, 36, 40, 17]; big = [2, 4, 5, 9, 6, 5, 6, 32]
col = ['#4a5568', '#718096', '#2f855a', '#2f855a', '#c05621', '#c05621', '#c05621', '#9b2c2c']
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6)); x = np.arange(len(arms))
for ax, v, t in [(axs[0], clus, 'distinct shapes among 51 chairs\n(clusters at voxel IoU ≥ 0.8; higher = more diverse)'), (axs[1], big, 'largest cluster: chairs that are near-copies\nof one build (lower = better)')]:
    ax.bar(x, v, color=col); ax.set_xticks(x); ax.set_xticklabels(arms, rotation=30, ha='right', fontsize=8.5)
    for xi, y in zip(x, v): ax.text(xi, y + .5, str(y), ha='center', fontsize=8)
    ax.set_title(t, fontsize=9.5); ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('Two shortcuts: DPO arms keep diversity but densify; RFT-nd keeps density but memorizes one chair (dev131)', fontsize=10, y=1.04)
p = OUT + 'tmp.png'; fig.savefig(p, dpi=150, bbox_inches='tight'); im = Image.open(p).convert('RGB'); os.remove(p)
if im.width > 1600: im = im.resize((1600, int(im.height * 1600 / im.width)), Image.LANCZOS)
im.save(OUT + 'P6_diversity.jpg', quality=80, optimize=True); print(os.path.getsize(OUT + 'P6_diversity.jpg') // 1000, 'KB')
