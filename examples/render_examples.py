import json,re,random,sys,os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
U='/mnt/user-data/uploads/26F-10423/project/runs/'
ev=json.load(open(U+'final/data/eval_tablechair.json'))
gt={x['object_id']:(x['caption'] if 'caption' in x else '',x['messages'][-1]['content']) for x in ev}
def load(fail,ps):
    F={b['object_id']:b for b in json.load(open(fail))['builds']}
    O={}
    for l in open(ps):
        r=json.loads(l); O[r['object_id']]=r['output']
    return F,O
P=load(U+'final/prefix/failures.json',U+'final/prefix/per_sample.jsonl')
E4=load(U+'examples_ep4/ep4_failures.json',U+'examples_ep4/ep4_per_sample.jsonl')
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def parse(t): return [tuple(map(int,m.groups())) for m in pat.finditer(t)]
def grounded(bs):
    n=len(bs); g=[b[4]==0 for b in bs]; ch=True
    def ov(a,b): return a[2]<b[2]+b[0] and b[2]<a[2]+a[0] and a[3]<b[3]+b[1] and b[3]<a[3]+a[1]
    while ch:
        ch=False
        for i in range(n):
            if g[i]: continue
            for j in range(n):
                if g[j] and abs(bs[i][4]-bs[j][4])==1 and ov(bs[i],bs[j]): g[i]=True; ch=True; break
    return g
def draw(ax,bs,title):
    if not bs: ax.set_title(title,fontsize=8); return
    g=grounded(bs); X=max(b[2]+b[0] for b in bs); Y=max(b[3]+b[1] for b in bs); Z=max(b[4] for b in bs)+1
    S=max(X,Y,Z,20); vox=np.zeros((S,S,S),bool); col=np.empty((S,S,S),object)
    for b,ok in zip(bs,g):
        vox[b[2]:b[2]+b[0],b[3]:b[3]+b[1],b[4]]=True; col[b[2]:b[2]+b[0],b[3]:b[3]+b[1],b[4]]='#c8c8c8' if ok else '#e0453a'
    ax.voxels(vox,facecolors=col,edgecolor='#555555',linewidth=0.15)
    ax.set_box_aspect((1,1,1.2)); ax.view_init(22,-55); ax.set_axis_off(); ax.set_title(title,fontsize=8)
ids=list(gt)
def info(F,o): b=F[0].get(o); return b
sel=[]
ep_only=[o for o in ids if E4[0][o]['stable@0'] and not P[0][o]['stable@0']]
longs=sorted([o for o in ids if E4[0][o]['n_bricks']>2*E4[0][o]['gt_bricks']],key=lambda o:-E4[0][o]['n_bricks']/E4[0][o]['gt_bricks'])
pr_only=[o for o in ids if P[0][o]['stable@0'] and not E4[0][o]['stable@0']]
both=[o for o in ids if P[0][o]['stable@0'] and E4[0][o]['stable@0']]
random.seed(0)
print('ep4-only stable',len(ep_only),'prefix-only',len(pr_only),'both',len(both),'long',len(longs))
sel=[('ep4 stable, ep2 not',o) for o in random.sample(ep_only,2)]+[('ep4 long >2×GT',o) for o in longs[:2]]+[('ep2 stable, ep4 not',random.choice(pr_only)),('both stable',random.choice(both))]
fig=plt.figure(figsize=(12,4*len(sel)))
for r,(tag,o) in enumerate(sel):
    cap,gtt=gt[o]; 
    for c,(name,bs,st) in enumerate([('GT',parse(gtt),None),('prefix ep2',parse(P[1][o]),P[0][o]),('prefix ep4',parse(E4[1][o]),E4[0][o])]):
        ax=fig.add_subplot(len(sel),3,r*3+c+1,projection='3d')
        t=f"{name}: {len(bs)} bricks" + ('' if st is None else f" | {'STABLE' if st['stable@0'] else 'unstable'} | floating {st['floating_bricks']}")
        draw(ax,bs,t)
    fig.text(0.01,1-(r+0.02)/len(sel),f"[{tag}] {cap[:150]}",fontsize=9,va='top',weight='bold')
plt.tight_layout(rect=(0,0,1,0.995)); out='/mnt/project-files/brickgpt-project/examples/ep2_vs_ep4_examples.png'; os.makedirs(os.path.dirname(out),exist_ok=True)
plt.savefig(out,dpi=110); print(out)
for tag,o in sel: print(tag,o,'gt',E4[0][o]['gt_bricks'],'ep2',P[0][o]['n_bricks'],P[0][o]['stable@0'],'ep4',E4[0][o]['n_bricks'],E4[0][o]['stable@0'])
