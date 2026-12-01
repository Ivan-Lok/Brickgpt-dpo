import json,re,random,collections,sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'src')
from brickrl.connectivity_guard import components
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
P=lambda t:[tuple(map(int,m.groups())) for m in pat.finditer(t)]
OUT='/mnt/project-files/brickgpt-project/diag_1130/'
ev=json.load(open('ev/eval_tablechair.json'))
GT={x['object_id']:P(x['messages'][-1]['content']) for x in ev}; CAP={x['object_id']:x['caption'] for x in ev}
def outs(a): return {json.loads(l)['object_id']:P(json.loads(l)['output']) for l in open(f'ev/{a}/per_sample.jsonl')}
FL={}
def stab(a):
    return {b['object_id']:b for b in json.load(open(f'ev/{a}/failures.json'))['builds']}
pal=['#bfc5cc','#9aa3ad','#d4d8dc','#aab2ba','#c9ced3']
def draw(ax,bs,title,hl=None):
    ax.set_axis_off(); ax.set_title(title,fontsize=7)
    if not bs: return
    comps=components(bs if hl is None else [b for k,b in enumerate(bs) if k not in hl]); grounded={i for c in comps if c['grounded'] for i in c['idx']}
    Z=max(b[4] for b in bs)+1; S=max(20,Z)
    vox=np.zeros((20,20,S),bool); col=np.empty((20,20,S),object)
    for k,(h,w,x,y,z) in enumerate(bs):
        c=pal[k%len(pal)] if k in grounded else '#e0453a'
        if hl is not None and k in hl: c='#1f6fe0'
        vox[x:x+h,y:y+w,z]=True; col[x:x+h,y:y+w,z]=c
    ax.voxels(vox,facecolors=col,edgecolor='#444',linewidth=0.12)
    ax.set_box_aspect((1,1,S/20)); ax.view_init(22,-55)
def grid(panels,cols,fn,title,w=3.2,h=3.0):
    rows=(len(panels)+cols-1)//cols
    fig=plt.figure(figsize=(w*cols,h*rows+0.6))
    for k,(bs,t,hl) in enumerate(panels):
        ax=fig.add_subplot(rows,cols,k+1,projection='3d'); draw(ax,bs,t,hl)
    fig.suptitle(title,fontsize=10); plt.tight_layout(rect=(0,0,1,0.97)); plt.savefig(OUT+fn,dpi=100); plt.close(fig); print(OUT+fn)
import textwrap
wr=lambda s,n=48: '\n'.join(textwrap.wrap(s,n)[:2])
