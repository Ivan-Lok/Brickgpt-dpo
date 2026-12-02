import json,sys,collections,numpy as np
sys.path.insert(0,'/mnt/project-files/brickgpt-project/notes/devcat/sheets/cmp_m2_m272_ld72/code')
from lib import parse,feats
D='/mnt/project-files/brickgpt-project/notes/devcat/'
M={'SFT':'sft','LD-72':'ld_prefix_72','LD-36':'ld_prefix_36','M1':'mc_m1','M2':'mc_m2'}
gt={json.loads(l)['object_id']:json.loads(l) for l in open('devcat.jsonl')}
def seq_air(bs):
    # per brick: placed with no contact below or above at placement time (z>0)
    c={};air=[]
    for (w,d,x,y,z) in bs:
        cells=[(a,b) for a in range(x,x+w) for b in range(y,y+d)]
        a_= z>0 and not any((a,b,z-1) in c or (a,b,z+1) in c for a,b in cells)
        air.append(a_)
        for a,b in cells: c[(a,b,z)]=1
    return air
def grounded_flags(bs):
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
    return [i not in seen for i in range(len(bs))]
OUT={}
bins=[(1,1),(2,2),(3,4),(5,8),(9,99)]
for name,d in M.items():
    S=[json.loads(l) for l in open(D+d+'/per_sample.jsonl')]
    OUT[name]={s['object_id']:s['output'] for s in S}
    rows=[];bysz=collections.defaultdict(lambda:[0,0,0])
    for s in S:
        bs=parse(s['output'])
        if not bs: continue
        f=feats(bs);air=seq_air(bs);fl=grounded_flags(bs)
        g=gt[s['object_id']]
        for b,a_,f_ in zip(bs,air,fl):
            ar=b[0]*b[1]
            for lo,hi in bins:
                if lo<=ar<=hi: bysz[(lo,hi)][0]+=1;bysz[(lo,hi)][1]+=a_;bysz[(lo,hi)][2]+=f_
        rows.append(dict(f, air=sum(air), airrate=np.mean(air), gtn=g['gt_n'],gth=g['gt_height'],cat=g['category_name']))
    tot=sum(v[0] for v in bysz.values())
    print(f"{name:6s} n={len(rows)} S(float0) {np.mean([r['stable'] for r in rows]):.3f} | air-placed bricks/build mean {np.mean([r['air'] for r in rows]):.1f} rate {sum(r['air'] for r in rows)/sum(r['n'] for r in rows):.3f} | N/GT med {np.median([r['n']/r['gtn'] for r in rows]):.2f} H-GT med {np.median([r['h']-r['gth'] for r in rows]):+.0f}")
    print('   size  share | air-rate | float-rate  ', ' '.join(f"{lo}-{hi}:{v[0]/tot:.2f}|{v[1]/v[0]:.3f}|{v[2]/v[0]:.3f}" for (lo,hi),v in sorted(bysz.items())))
    json.dump(rows,open(f'rows_{name}.json','w'),default=float)
