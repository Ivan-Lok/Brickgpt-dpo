"""Re-legolize GT builds with large staggered bricks (same voxels). AI-generated 2026-11-30, see AI_USE_LOG.md.
usage: python3 relego.py in.jsonl out.jsonl"""
import json,re,sys
from collections import Counter
sys.path.insert(0,'src')
from brickrl.connectivity_guard import components
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
P=lambda t:[tuple(map(int,m.groups())) for m in pat.finditer(t)]
DIMS=[(2,6),(6,2),(2,4),(4,2),(1,8),(8,1),(1,6),(6,1),(2,2),(1,4),(4,1),(1,2),(2,1),(1,1)]
def relayer(cells,below_id,z):
    cells=set(cells); out=[]
    while cells:
        best=None
        for (x,y) in cells:
            for h,w in DIMS:
                cc=[(x+i,y+j) for i in range(h) for j in range(w)]
                if all(c in cells for c in cc):
                    nb=len({below_id[c] for c in cc if c in below_id})
                    key=(h*w,nb,-x,-y)
                    if best is None or key>best[0]: best=(key,(h,w,x,y,z),cc)
        out.append(best[1]); cells-=set(best[2])
    return out
def relego(bs):
    Z=max(b[4] for b in bs)+1; layers=[set() for _ in range(Z)]
    for h,w,x,y,z in bs:
        for i in range(h):
            for j in range(w): layers[z].add((x+i,y+j))
    out=[]; below={}
    for z in range(Z):
        L=relayer(layers[z],below,z); out+=L
        below={}
        for k,(h,w,x,y,_) in enumerate(L):
            for i in range(h):
                for j in range(w): below[(x+i,y+j)]=k
    return sorted(out,key=lambda b:(b[4],-b[2],-b[3]))
def fl(bs): return sum(len(c['idx']) for c in components(bs) if not c['grounded'])
if __name__=='__main__':
    rows=[json.loads(l) for l in open(sys.argv[1])]; st=Counter(); n0=n1=s0=s1=0
    with open(sys.argv[2],'w') as f:
        for r in rows:
            g=P(r['chosen_txt']); new=relego(g)
            assert sum(h*w for h,w,*_ in g)==sum(h*w for h,w,*_ in new)
            f0,f1=fl(g),fl(new); st['floating_gt>0']+=f0>0; st['floating_new>0']+=f1>0
            n0+=len(g); n1+=len(new); s0+=sum(h*w<=2 for h,w,*_ in g); s1+=sum(h*w<=2 for h,w,*_ in new)
            r=dict(r); r['chosen_txt']=''.join(f"{h}x{w} ({x},{y},{z})\n" for h,w,x,y,z in new); r['variant']='gt_large'; r['n_w']=str(len(new))
            f.write(json.dumps(r)+'\n')
    print(dict(st), 'bricks GT',n0,'-> large',n1, f'({n1/n0:.0%})', 'small share GT %.2f -> %.2f'%(s0/n0,s1/n1))
