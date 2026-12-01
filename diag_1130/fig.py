import json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageChops
import numpy as np
def crop(p):
    im=Image.open(p).convert('RGB'); a=np.asarray(im).astype(int)
    bg=a[2,2]; m=(np.abs(a-bg).sum(2)>40)
    ys,xs=np.where(m)
    if len(xs)==0: return im
    pad=15; return im.crop((max(0,xs.min()-pad),max(0,ys.min()-pad),min(a.shape[1],xs.max()+pad),min(a.shape[0],ys.max()+pad)))
R='/tmp/claude-0/r/'
ex=[('ddbcb5a22a0c3aab35de8f8daf95ff3e','A  Stack to ceiling','"Circular table, raised top"  GT 5 layers / 93 bricks → ep4 18 layers / 407'),
    ('23e1e8b7ea54079cd5217e3e48d1c0d9','A  Stack to ceiling','"Simple table, flat top"  GT 6 layers → ep4 18 layers'),
    ('b7eecafd15147c01fabd49ee8315e8b9','B  Repeated layers','"L-shaped table"  ep4: 14 consecutive copy-layers (SFT 0)'),
    ('61fafe333f8c79c78716341f2dff4249','B  Repeated layers','"Square table, four legs"  ep4: 10 copy-layers'),
    ('9a864d5de972a8c7cb686b8b855fed61','C  1x1 detail loss','"Chair, tall backrest"  1x1 share GT 64% → SFT 33% → ep4 6%'),
    ('d4b5f8edc72b4676f4175ee3a177350a','C  1x1 detail loss','"Chair, legs extend"  1x1 share GT 41% → ep4 6%')]
ms=[('gt','GT'),('sft','SFT'),('prefix','DPO ep2'),('prefix_ep4','DPO ep4')]
fig,ax=plt.subplots(len(ex),4,figsize=(11,2.9*len(ex)))
for i,(o,tag,t) in enumerate(ex):
    for j,(m,mn) in enumerate(ms):
        a=ax[i,j]; a.axis('off')
        try: a.imshow(crop(R+f'{m}_{o}.png'))
        except: pass
        if i==0: a.set_title(mn,fontsize=13,weight='bold')
    ax[i,0].text(-0.05,0.5,tag,transform=ax[i,0].transAxes,rotation=90,va='center',ha='right',fontsize=11,weight='bold')
    ax[i,0].text(0,-0.04,t,transform=ax[i,0].transAxes,fontsize=10,va='top')
plt.tight_layout(); plt.savefig('/mnt/project-files/examples_1130/odd_patterns_examples.png',dpi=110)
# metrics chart
M=json.load(open('metrics.json'))
extra={'GT':(0.0,0.191),'sft':(4/47,.145),'ep2':(2/47,.16),'ep3':(8/47,.183),'ep4':(16/47,.359),'sftsup_ep4':(14/47,.328),'sft_support':(7/47,.107)}
order=['GT','sft','sft_support','ep2','ep3','ep4','sftsup_ep4']
lab=['GT','SFT','sft_sup','ep2','ep3','ep4','sftsup\nep4']
panels=[('A  Low objects (GT≤10 layers)\nbuilt to full height',[extra[m][0] for m in order]),
        ('B  Layer = copy of layer z-2',[M[m]['rep_layer_minus2'] for m in order]),
        ('B  Builds with ≥6 consecutive\ncopy-layers',[extra[m][1] for m in order]),
        ('C  1x1 brick share (detail)',[M[m]['share1x1'] for m in order]),
        ('C  Big brick share\n(2x6/6x2/2x4/4x2/1x8/8x1)',[M[m]['big'] for m in order]),
        ('D  Distinct first bricks\n(of 131)',[M[m]['first_distinct'] for m in order])]
cols=['#555']+['#4a7fc1']*2+['#e07b39']*4
fig,ax=plt.subplots(2,3,figsize=(13,7))
for a,(t,v) in zip(ax.flat,panels):
    a.bar(range(len(v)),v,color=cols); a.set_xticks(range(len(v))); a.set_xticklabels(lab,fontsize=8.5)
    a.axhline(v[0],color='#555',ls='--',lw=1); a.set_title(t,fontsize=10.5)
    for k,x in enumerate(v): a.text(k,x,f'{x:.2f}' if x<1.5 else f'{int(x)}',ha='center',va='bottom',fontsize=8)
    a.spines[['top','right']].set_visible(False)
fig.suptitle('Non-general patterns, 131 eval prompts (grey=GT, blue=SFT-family, orange=DPO)',fontsize=12)
plt.tight_layout(); plt.savefig('/mnt/project-files/examples_1130/odd_patterns_metrics.png',dpi=110)
