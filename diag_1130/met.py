import json,re,collections,statistics as st
import numpy as np
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
P=lambda t:[tuple(map(int,m.groups())) for m in pat.finditer(t)]
ev=json.load(open('ev/eval_tablechair.json'))
GT={x['object_id']:P(x['messages'][-1]['content']) for x in ev}
def outs(a): return {json.loads(l)['object_id']:P(json.loads(l)['output']) for l in open(f'ev/{a}/per_sample.jsonl')}
def met(bs):
    if not bs: return None
    Z=max(b[4] for b in bs)+1; g=np.zeros((20,20,Z),bool)
    for h,w,x,y,z in bs: g[x:x+h,y:y+w,z]=True
    small=sum((h*w)<=2 for h,w,*_ in bs)/len(bs)
    occ=g[:,:,1:].sum(); over=(g[:,:,1:]&~g[:,:,:-1]).sum()/max(1,occ)   # overhang cells
    # jaggedness: per layer perimeter / sqrt(area) (compactness), averaged
    jag=[]
    for z in range(Z):
        L=g[:,:,z]; a=L.sum()
        if a==0: continue
        per=(L[1:,:]!=L[:-1,:]).sum()+(L[:,1:]!=L[:,:-1]).sum()+L[0,:].sum()+L[-1,:].sum()+L[:,0].sum()+L[:,-1].sum()
        jag.append(per/(4*np.sqrt(a)))
    # layer-to-layer change
    d=[ (g[:,:,z]^g[:,:,z+1]).sum()/max(1,(g[:,:,z]|g[:,:,z+1]).sum()) for z in range(Z-1)]
    left=sum(x<=1 for h,w,x,y,z in bs)/len(bs)
    return dict(n=len(bs),small=small,overhang=over,jag=st.mean(jag),dlayer=st.mean(d) if d else 0,left=left)
arms={'GT':GT}
for a in ['sft','sft_guard','sftsup','prefix','ep4','sftsup_ep4']: arms[a]=outs(a)
ids=list(GT)
print(f"{'arm':12s}"+''.join(f"{k:>10s}" for k in ['n','small','overhang','jag','dlayer','left']))
for a,O in arms.items():
    M=[met(O.get(i,[])) for i in ids]; M=[m for m in M if m]
    print(f"{a:12s}"+''.join(f"{st.mean(m[k] for m in M):10.3f}" for k in ['n','small','overhang','jag','dlayer','left']))
for a in ['GT','sft','sftsup','ep4']:
    c=collections.Counter(f"{h}x{w}" for O in [arms[a]] for i in ids for h,w,*_ in O.get(i,[])); t=sum(c.values())
    print(a, ' '.join(f"{k}:{v/t:.2f}" for k,v in c.most_common(8)))
print('--- memorization: distinct first-15-brick openings / builds; mean pairwise Jaccard of cell sets')
def cells(bs):
    return {(x+i,y+j,z) for h,w,x,y,z in bs for i in range(h) for j in range(w)}
import itertools,random
random.seed(0)
for a,O in arms.items():
    op=collections.Counter(tuple(O[i][:15]) for i in ids if O.get(i)); 
    C=[cells(O[i]) for i in ids if O.get(i)]
    pr=random.sample(list(itertools.combinations(range(len(C)),2)),2000)
    jac=st.mean(len(C[p]&C[q])/len(C[p]|C[q]) for p,q in pr)
    xs=[x for i in ids for h,w,x,y,z in O.get(i,[])]; ys=[y for i in ids for h,w,x,y,z in O.get(i,[])]
    print(f"{a:12s} distinct_openings {len(op)}/{len(C)}  max_dup {op.most_common(1)[0][1]}  pairJaccard {jac:.3f}  x0 {sum(x==0 for x in xs)/len(xs):.3f} y>=18 {sum(y>=18 for y in ys)/len(ys):.3f}")
