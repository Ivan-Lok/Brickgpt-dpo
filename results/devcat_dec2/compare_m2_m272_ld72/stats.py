import sys,os,numpy as np,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import parse,feats
from load import gens,devcat
dc=devcat()
M={'SFT':gens('dc_sft'),'LD-72':gens('dc_ld72'),'M2-72':gens('dc_m2_72'),'M2':gens('dc_m2')}
def agg(ids,label):
    print(f'\n== {label} n={len(ids)}')
    print('model   S(float=0) medN  medH  H>=GT+5 H>=19 fill>.6 1x1   area  float/b')
    rows={}
    G=[feats(parse(dc[i]['gt_bricks'])) for i in ids]
    print(f"GT      {'':9} {np.median([g['n'] for g in G]):5.0f} {np.median([g['h'] for g in G]):5.0f} {'':7} {np.mean([g['h']>=19 for g in G]):5.2f} {np.mean([g['fill']>.6 for g in G]):7.2f} {np.mean([g['one'] for g in G]):5.2f} {np.mean([g['area'] for g in G]):5.1f}")
    for m,g in M.items():
        F=[feats(parse(g[i]['output'])) for i in ids if i in g]
        if len(F)<len(ids): continue
        print(f"{m:7} {np.mean([f['stable'] for f in F]):9.3f} {np.median([f['n'] for f in F]):5.0f} {np.median([f['h'] for f in F]):5.0f} {np.mean([f['h']>=gg['h']+5 for f,gg in zip(F,G)]):7.2f} {np.mean([f['h']>=19 for f in F]):5.2f} {np.mean([f['fill']>.6 for f in F]):7.2f} {np.mean([f['one'] for f in F]):5.2f} {np.mean([f['area'] for f in F]):5.1f} {np.mean([f['float'] for f in F]):6.1f}")
    return
ov=sorted(set(M['M2-72'])); allid=sorted(dc)
agg(ov,'overlap (M2-72 done)')
agg(allid,'full devcat 201')
# per category S on full for SFT/LD72/M2, and overlap for M2-72
print('\ncat  n  SFT LD72 M2 | n72 LD72 M2-72 M2  (medN LD72/M2-72/M2 vs GT)')
cats=collections.defaultdict(list)
for i in allid: cats[dc[i]['category_name']].append(i)
for c,ids in sorted(cats.items()):
    s=lambda m,ii: np.mean([feats(parse(M[m][i]['output']))['stable'] for i in ii]) if ii else float('nan')
    o=[i for i in ids if i in M['M2-72']]
    mn=lambda m,ii: np.median([len(parse(M[m][i]['output'])) for i in ii]) if ii else float('nan')
    print(f"{c:9} {len(ids):2} {s('SFT',ids):.2f} {s('LD-72',ids):.2f} {s('M2',ids):.2f} | {len(o):2} {s('LD-72',o):.2f} {s('M2-72',o):.2f} {s('M2',o):.2f}  N {mn('LD-72',ids):.0f}/{mn('M2-72',o):.0f}/{mn('M2',ids):.0f} GT {np.median([len(parse(dc[i]['gt_bricks'])) for i in ids]):.0f}")
# paired wins on overlap
def W(a,b,ids):
    w=l=0
    for i in ids:
        x=feats(parse(M[a][i]['output']))['stable'];y=feats(parse(M[b][i]['output']))['stable']
        w+=x and not y; l+=y and not x
    return w,l
print('\npaired (wins/losses, float proxy): M2-72 vs LD-72 ov',W('M2-72','LD-72',ov),' M2 vs LD-72 ov',W('M2','LD-72',ov),' M2 vs LD-72 full',W('M2','LD-72',allid),' M2-72 vs M2 ov',W('M2-72','M2',ov))
