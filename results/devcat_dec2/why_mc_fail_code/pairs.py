import json,sys,collections,numpy as np
sys.path.insert(0,'/mnt/project-files/brickgpt-project/notes/devcat/sheets/cmp_m2_m272_ld72/code')
from lib import parse,feats
P='/mnt/project-files/brickgpt-project/notes/prefix_big/'
U=[json.loads(l) for l in open(P+'train_union.jsonl')]
mc_ids=set(json.loads(l)['pair_id'] for l in open(P+'train_mc.jsonl'))
def occ(bs):
    c={}
    for i,(w,d,x,y,z) in enumerate(bs):
        for a in range(x,x+w):
            for b in range(y,y+d): c[(a,b,z)]=i
    return c
def supported(prefix,b):
    w,d,x,y,z=b
    if z==0: return True
    c=occ(prefix)
    return any((a,bb,z-1) in c or (a,bb,z+1) in c for a in range(x,x+w) for bb in range(y,y+d))
def under_frac(prefix,b):
    w,d,x,y,z=b
    if z==0: return 1.0
    c=occ(prefix); return np.mean([(a,bb,z-1) in c for a in range(x,x+w) for bb in range(y,y+d)])
rows=[]
for r in U:
    pre=parse(r['prefix_txt']);ch=parse(r['chosen_txt']);rj=parse(r['rejected_txt'])
    if not ch or not rj: continue
    set_='MC' if r['pair_id'] in mc_ids else 'CT'
    if set_=='MC' and r.get('category_name') is None: continue
    fc=feats(pre+ch); fr=feats(pre+rj)
    c0,r0=ch[0],rj[0]
    # where in rejected suffix is first floating brick (proxy, connectivity of prefix+suffix up to k)
    def first_float(suf):
        for k in range(1,len(suf)+1):
            if feats(pre+suf[:k])['float']>0: return k
        return None
    rows.append(dict(set=set_,cat=r.get('category_name') or 'chair/table',cap=r['caption'],pid=r['pair_id'],
      nw=len(ch),nl=len(rj),npre=len(pre),
      c0_1x1=c0[0]*c0[1]==1,r0_1x1=r0[0]*r0[1]==1,c0a=c0[0]*c0[1],r0a=r0[0]*r0[1],
      c0_sup=supported(pre,c0),r0_sup=supported(pre,r0),r0_under=under_frac(pre,r0),c0_under=under_frac(pre,c0),
      r0z=r0[4],c0z=c0[4],same_pos=(c0[2:]==r0[2:]),same_dims=(c0[:2]==r0[:2]),
      r_ff=first_float(rj),
      dH=fc['h']-fr['h'],dN=fc['n']-fr['n'],dA=np.mean([b[0]*b[1] for b in ch])-np.mean([b[0]*b[1] for b in rj]),
      d1=np.mean([b[0]*b[1]==1 for b in ch])-np.mean([b[0]*b[1]==1 for b in rj]),dF=fc['fill']-fr['fill'],
      ch_h=fc['h'],rj_h=fr['h'],ch_fill=fc['fill']))
json.dump(rows,open('pairrows.json','w'),default=lambda o: o.item() if hasattr(o,'item') else str(o))
def S(rs,name):
    a=lambda k: np.mean([r[k] for r in rs])
    sg=lambda k: (np.mean([r[k]>0 for r in rs]),np.mean([r[k]<0 for r in rs]))
    print(f"{name:12s} n={len(rs):3d} nw/nl med {np.median([r['nw'] for r in rs]):.0f}/{np.median([r['nl'] for r in rs]):.0f} "
      f"r0 supported {a('r0_sup'):.2f} r0_underfrac {a('r0_under'):.2f} c0_under {a('c0_under'):.2f} | r_firstfloat idx med {np.median([r['r_ff'] or 0 for r in rs]):.0f} none {np.mean([r['r_ff'] is None for r in rs]):.2f} | "
      f"samepos {a('same_pos'):.2f} samedims {a('same_dims'):.2f} | r0 1x1 {a('r0_1x1'):.2f} c0 1x1 {a('c0_1x1'):.2f} | "
      f"dArea>0/<0 {sg('dA')[0]:.2f}/{sg('dA')[1]:.2f} dH>0/<0 {sg('dH')[0]:.2f}/{sg('dH')[1]:.2f} dN>0/<0 {sg('dN')[0]:.2f}/{sg('dN')[1]:.2f} dFill>0 {sg('dF')[0]:.2f} | stab-token share {np.mean([1/max(r['nw'],r['nl']) for r in rs]):.3f}")
for s in ['CT','MC']: S([r for r in rows if r['set']==s],s)
print('per category (MC), sign of chosen-rejected: frac dA>0, dH>0, dN>0, mean dH')
for c,n in collections.Counter(r['cat'] for r in rows if r['set']=='MC').most_common():
    rs=[r for r in rows if r['cat']==c]
    if n<10: continue
    print(f"  {c:10s} {n:3d} dA>0 {np.mean([r['dA']>0 for r in rs]):.2f} dH>0 {np.mean([r['dH']>0 for r in rs]):.2f} dH<0 {np.mean([r['dH']<0 for r in rs]):.2f} meandH {np.mean([r['dH'] for r in rs]):+.1f} dN>0 {np.mean([r['dN']>0 for r in rs]):.2f} r0_1x1 {np.mean([r['r0_1x1'] for r in rs]):.2f} c0_1x1 {np.mean([r['c0_1x1'] for r in rs]):.2f} r0sup {np.mean([r['r0_sup'] for r in rs]):.2f}")
