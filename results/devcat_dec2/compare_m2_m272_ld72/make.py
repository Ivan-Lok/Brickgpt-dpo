import sys,os,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load import gens,devcat,dev131
from sheet import sheet
OUT=sys.argv[1];os.makedirs(OUT,exist_ok=True)
dc=devcat()
M={'SFT':gens('dc_sft'),'LD-72':gens('dc_ld72'),'M2-72':gens('dc_m2_72'),'M2':gens('dc_m2')}
cols=['GT','SFT','LD-72','M2-72','M2']
cats=collections.defaultdict(list)
for i in sorted(dc): cats[dc[i]['category_name']].append(i)
pick=[]
for c,ids in sorted(cats.items()):
    o=[i for i in ids if i in M['M2-72']] or ids   # deterministic: first 2 by object id, prefer M2-72-available
    for i in o[:2]: pick.append((c,i))
def row(c,i):
    d={'GT':dc[i]['gt_bricks']}
    for m,g in M.items(): d[m]=g[i]['output'] if i in g else None
    return (c,dc[i]['caption'],d)
groups=[pick[k:k+8] for k in range(0,len(pick),8)]
for gi,g in enumerate(groups):
    cs=sorted(set(c for c,_ in g))
    sheet([row(c,i) for c,i in g],cols,f'{OUT}/devcat_{gi+1}_{"_".join(cs)}.png',f'devcat (new categories) - GT vs SFT vs LD-72 vs M2-72 vs M2   [red = floating brick]   sheet {gi+1}/{len(groups)}')
    print('ok',gi)
# dev131
D=dev131()
G131={'SFT':gens('d131_sft'),'LD-72':gens('d131_ld72'),'M2':gens('d131_m2')}
ids=sorted(G131['M2'])
extra=[i for i in sorted(D) if i not in ids][:5]
rows=[]
for i in ids+extra:
    d={'GT':D[i]['gt_bricks'],'M2-72':None}
    for m,g in G131.items(): d[m]=g[i]['output'] if i in g else None
    cat='chair' if D[i]['category_id']=='03001627' else 'table'
    rows.append((cat,D[i]['caption'],d))
sheet(rows,cols,f'{OUT}/dev131_chair_table.png','dev131 chair/table - M2 dev131 eval only 3/131 done; M2-72 dev131 not run   [red = floating]')
print('ok131')
