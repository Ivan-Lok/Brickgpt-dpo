"""usage: python3 render_repair_samples.py <runA dir> <res.json (b,c)> <gurobi json> <outdir>  (AI-generated 2026-11-30)"""
import json,glob,sys,textwrap
sys.path.insert(0,'/mnt/project-files/brickgpt-project/llm_repair')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from brickrl.connectivity_guard import components
from pipeline import P
runA,resf,gf,out=sys.argv[1:5]
G=json.load(open(gf)); B=json.load(open(resf))
pal=['#bfc5cc','#9aa3ad','#d4d8dc','#aab2ba','#c9ced3']
def cells(bs): return {(x+i,y+j,z) for h,w,x,y,z in bs for i in range(h) for j in range(w)}
def diff(a,b): A,Bc=cells(a),cells(b); return len(A^Bc)/max(1,len(A|Bc))
def draw(ax,bs,title,hl=set()):
    ax.set_axis_off(); ax.set_title(title,fontsize=7)
    if not bs: return
    g={i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z=max(b[4] for b in bs)+1;S=max(20,Z);vox=np.zeros((20,20,S),bool);col=np.empty((20,20,S),object)
    for k,(h,w,x,y,z) in enumerate(bs):
        c=('#1f6fe0' if k in hl else pal[k%5]) if k in g else '#e0453a'
        vox[x:x+h,y:y+w,z]=True;col[x:x+h,y:y+w,z]=c
    ax.voxels(vox,facecolors=col,edgecolor='#444',linewidth=0.12);ax.set_box_aspect((1,1,S/20));ax.view_init(22,-55)
def st(key,n='repair'):
    g=G.get(key,{}).get(n); return '' if not g else (' | STABLE' if g['stable'] else ' | UNSTABLE')
def wr(s): return '\n'.join(textwrap.wrap(s,46)[:2])
def label(d): return 'LITTLE' if d<0.1 else ('MEDIUM' if d<0.3 else 'HEAVY')
# ---- A
rows=[]
for f in sorted(glob.glob(f'{runA}/*.json')):
    if f.endswith('summary.json'):continue
    r=json.load(open(f)); rows.append(r)
sel=[r for r in rows if r['checks']['floating']==0]+[r for r in rows if r['checks']['floating']>0]
sel=sel[:5]
fig=plt.figure(figsize=(13,3.2*len(sel)+0.7))
for i,r in enumerate(sel):
    pb=P(r['prefix_txt']);rj=P(r['rejected_txt']);ch=P(r['chosen_txt']);rp=P(r['repair_txt']);gt=P(r['gt_txt'])
    d=diff(pb+rj,pb+rp); key=f"a_{r['id']}"
    ps=[(gt,f"GT {len(gt)} bricks\n{wr(r['caption'])}",set()),(pb+rj,f"original rejected (GG) +{len(rj)}",set(range(len(pb),len(pb)+len(rj)))),
        (pb+ch,f"original chosen (model) +{len(ch)}",set(range(len(pb),len(pb)+len(ch)))),
        (pb+rp,f"REPAIRED +{len(rp)}{st(key)} | float={r['checks']['floating']} | {label(d)} change vs rejected ({d:.0%})",set(range(len(pb),len(pb)+len(rp))))]
    for j,(bs,t,h) in enumerate(ps): draw(fig.add_subplot(len(sel),4,i*4+j+1,projection='3d'),bs,t,h)
fig.suptitle('(a) rollback pair: repair from stable prefix (DeepSeek plan -> tiler). blue = continuation, red = floating',fontsize=10)
plt.tight_layout(rect=(0,0,1,0.98));plt.savefig(out+'/S_a_rollback_repair.png',dpi=95);plt.close(fig)
# ---- B, C
for tag,fn,ttl,srcname in (('b','S_b_ep4_lightrepair.png','(b) ep4 output, light repair / hole-fill (stable, shape ok)','original ep4'),('c','S_c_gt_redo.png','(c) GT re-done lightly (cases where ep4 ran away: >2x GT bricks or too tall)','GT (source)')):
    ks=[k for k in B if B[k]['tag']==tag]
    fig=plt.figure(figsize=(13,3.2*len(ks)+0.7))
    for i,k in enumerate(ks):
        v=B[k];gt=P(v['gt_txt']);ep=P(v['ep4_txt']);src=P(v['src_txt']);rp=P(v['repaired_txt'])
        d=diff(src,rp)
        ps=[(gt,f"GT {len(gt)} bricks\n{wr(v['caption'])}"),(ep,f"original ep4 {len(ep)} bricks"+(st(k+'_src')) if tag=='b' else f"original ep4 {len(ep)} bricks (runaway)"),
            (rp,f"REPAIRED {len(rp)}{st(k)} | float={v['floating']} | {label(d)} change vs {srcname} ({d:.0%})"),(None,wr(v['why'] or ''))]
        for j,(bs,t) in enumerate(ps):
            ax=fig.add_subplot(len(ks),4,i*4+j+1,projection='3d')
            if bs is None: ax.set_axis_off(); ax.text2D(0,0.5,t,fontsize=7,wrap=True,transform=ax.transAxes); continue
            draw(ax,bs,t)
    fig.suptitle(ttl+'   [4th column: LLM one-line reason]',fontsize=10);plt.tight_layout(rect=(0,0,1,0.98));plt.savefig(out+'/'+fn,dpi=95);plt.close(fig)
print('done')
