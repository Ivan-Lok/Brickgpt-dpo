import re,json,os,ast,collections
import numpy as np
R=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def parse(s):
    return [tuple(map(int,m.groups())) for m in R.finditer(s or '')]
def feats(bs):
    if not bs: return dict(n=0,h=0,float=0,stable=False,fill=0,one=0,area=0)
    cells={}
    for i,(w,d,x,y,z) in enumerate(bs):
        for a in range(x,x+w):
            for b in range(y,y+d): cells[(a,b,z)]=i
    adj=collections.defaultdict(set)
    for (a,b,z),i in cells.items():
        j=cells.get((a,b,z+1))
        if j is not None and j!=i: adj[i].add(j);adj[j].add(i)
    seen=set(i for i,bb in enumerate(bs) if bb[4]==0);st=list(seen)
    while st:
        i=st.pop()
        for j in adj[i]:
            if j not in seen: seen.add(j);st.append(j)
    fl=len(bs)-len(seen)
    xs=[c[0] for c in cells];ys=[c[1] for c in cells];zs=[c[2] for c in cells]
    vol=(max(xs)-min(xs)+1)*(max(ys)-min(ys)+1)*(max(zs)-min(zs)+1)
    return dict(n=len(bs),h=max(zs)+1,float=fl,stable=fl==0,fill=len(cells)/vol,
                one=sum(1 for b in bs if b[0]*b[1]==1)/len(bs),area=np.mean([b[0]*b[1] for b in bs]))
