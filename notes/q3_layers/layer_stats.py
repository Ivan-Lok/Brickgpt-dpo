import json,glob,re,sys,collections,statistics as st
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def parse(t): return [tuple(map(int,m.groups())) for m in pat.finditer(t)]
def vox(bs):
    S=set()
    for h,w,x,y,z in bs:
        for i in range(h):
            for j in range(w): S.add((x+i,y+j,z))
    return S
def stats(bs):
    zs=[b[4] for b in bs]
    desc=sum(1 for a,b in zip(zs,zs[1:]) if b<a)
    gaps=sum(1 for a,b in zip(sorted(set(zs)),sorted(set(zs))[1:]) if b-a>1)
    # within-layer order violation vs (x desc, y desc)
    wo=0;n=0
    for a,b in zip(bs,bs[1:]):
        if a[4]==b[4]:
            n+=1
            if (b[2],b[3])>(a[2],a[3]): wo+=1
    V=vox(bs)
    # floating: brick with no voxel below and z>0
    fl=0
    for h,w,x,y,z in bs:
        if z==0: continue
        if not any((x+i,y+j,z-1) in V for i in range(h) for j in range(w)): fl+=1
    return dict(n=len(bs),H=max(zs)+1 if zs else 0,desc=desc,gaps=gaps,wo=wo/max(n,1),float=fl/max(len(bs),1),V=V)
def layer_iou(A,B):
    zs=set(z for *_,z in A)|set(z for *_,z in B); r=[]
    for z in zs:
        a={p for p in A if p[2]==z}; b={p for p in B if p[2]==z}
        r.append(len(a&b)/len(a|b))
    return st.mean(r) if r else 0
def iou(A,B): return len(A&B)/max(len(A|B),1)
for d in sys.argv[1:]:
    R=collections.defaultdict(list); G=collections.defaultdict(list)
    for f in glob.glob(d+'/*.json'):
        j=json.load(open(f)); gt=parse(j['messages'][-1]['content']); out=parse(j['output'])
        if not out: continue
        s=stats(out); g=stats(gt)
        for k in ['n','H','desc','gaps','wo','float']: R[k].append(s[k]); G[k].append(g[k])
        R['iou3d'].append(iou(s['V'],g['V'])); R['layer_iou'].append(layer_iou(s['V'],g['V']))
        R['Hdiff'].append(s['H']-g['H'])
        # within-layer fill: voxels / bbox area per layer
        def fill(V):
            out=[]
            for z in set(p[2] for p in V):
                L=[p for p in V if p[2]==z]; xs=[p[0] for p in L]; ys=[p[1] for p in L]
                out.append(len(L)/((max(xs)-min(xs)+1)*(max(ys)-min(ys)+1)))
            return st.mean(out)
        R['layerfill'].append(fill(s['V'])); G['layerfill'].append(fill(g['V']))
    print(f'== {d} (n={len(R["n"])})')
    for k in R: print(f'  {k:10s} model={st.mean(R[k]):.3f}' + (f'  gt={st.mean(G[k]):.3f}' if k in G else ''))
    print('  frac with any z-decrease', sum(1 for x in R['desc'] if x>0)/len(R['desc']), ' frac with z-gap', sum(1 for x in R['gaps'] if x>0)/len(R['gaps']))
