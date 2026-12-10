# RFT-nd v2 selection with red-team filters (AI-generated, Claude 2026-12-01). CPU only.
import json,numpy as np,collections,random
exec(open('rft_pool.py').read().split("R=rows")[0].replace("print('samples'","0 and print('samples'"))
def rep(bs):
    if not bs: return np.nan
    Z=max(b[4] for b in bs)+1; L=[frozenset((h,w,x,y) for h,w,x,y,z in bs if z==k) for k in range(Z)]
    return np.mean([L[z]==L[z-2] for z in range(2,Z)]) if Z>2 else 0.0
for s_id,s in S.items(): pass
sm={ (s['prefix_id'],s['sample_id']):s for s in S.values()}
for r,s in zip(rows,[None]*len(rows)): pass
# recompute rows with rep + caption len
R=[]
for s in S.values():
    p=pool[s['prefix_id']]; b=parse(s['continuation_txt']); g=parse(p['gt_bricks'])
    f=feats(b); gf=feats(g)
    if not f or not gf: continue
    R.append(dict(pid=s['prefix_id'],sid=s['sample_id'],uid=p['uid'],cat=p['category'],cap=p['caption'],txt=s['continuation_txt'],
      ok=str(s['eos'])=='True' and str(s['stable_strict'])=='True',eos=str(s['eos'])=='True',f=f,g=gf,rep=rep(b),grep=rep(g)))
E=[r for r in R if r['eos']]
def desc(name,X):
    c=collections.Counter(r['cat'] for r in X)
    print(f"{name:28s} n={len(X):4d} caps={len({r['pid'] for r in X}):4d} chair%={c['03001627']/len(X):.2f} caplen={np.mean([len(r['cap'].split()) for r in X]):5.1f} "
      f"n/GT={np.mean([r['f']['n']/r['g']['n'] for r in X]):.2f} h/GT={np.mean([r['f']['height']/r['g']['height'] for r in X]):.2f} "
      f"small={np.mean([r['f']['small'] for r in X]):.3f} fill={np.mean([r['f']['fill'] for r in X]):.3f} rep={np.mean([r['rep'] for r in X]):.2f} (GTrep {np.mean([r['grep'] for r in X]):.2f})")
desc('all ep2 EOS',E); desc('stable',[r for r in E if r['ok']]); desc('unstable',[r for r in E if not r['ok']])
F1=[r for r in E if r['ok'] and r['f']['fill']<=r['g']['fill']+.1 and r['f']['n']/r['g']['n']>=.7]; desc('v1 (387)',F1)
F2=[r for r in F1 if r['rep']<=r['grep']+.1]; desc('v2 +rep<=GTrep+.1',F2)
# one sample per caption, rebalance category to EOS pool share
random.seed(0); byp={}
for r in sorted(F2,key=lambda r:r['sid']): byp.setdefault(r['pid'],r)
U=list(byp.values()); share=np.mean([r['cat']=='03001627' for r in E])
ch=[r for r in U if r['cat']=='03001627']; tb=[r for r in U if r['cat']!='03001627']
# keep all of the scarcer side, subsample the other to pool share
nt=len(tb); nc=round(nt*share/(1-share))
if nc>len(ch): nc=len(ch); nt=round(nc*(1-share)/share)
F3=random.sample(ch,nc)+random.sample(tb,nt); desc('v2 1/cap cat-balanced',F3)
json.dump([dict(sample_id=r['sid'],prefix_id=r['pid'],uid=r['uid'],category=r['cat'],caption=r['cap'],bricks_txt=r['txt']) for r in F3],
  open('/mnt/project-files/brickgpt-project/notes/objective_ideas/rft_nd_v2_selection.json','w'))
