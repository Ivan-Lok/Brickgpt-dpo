"""Success sheets: prompts where SFT is UNSTABLE (Gurobi tol 1e-6) and LD-72 is STABLE at both tols.
Deterministic pick: first 2 object ids (sorted) per category; no visual selection."""
import sys,os,json,glob,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sheet import sheet
DL,DC,OUT=sys.argv[1:4]
def gurobi(p): return {b['object_id']:b for b in json.load(open(p))['builds']}
def gen_list(p): return {x['object_id']:x for x in json.load(open(p))}
dc={json.loads(l)['object_id']:json.loads(l) for l in open(DL+'/devcat.jsonl')}
G={'SFT':gurobi(DC+'/sft/failures.json'),'LD-72':gurobi(DC+'/ld_prefix_72/failures.json')}
O={'SFT':gen_list(DC+'/sft/generated_dataset.json'),'LD-72':gen_list(DC+'/ld_prefix_72/generated_dataset.json')}
O['M2-72']={json.load(open(f))['object_id']:json.load(open(f)) for f in glob.glob(DL+'/m2_72/generations/*.json')}
def mark(g): return f"Gurobi {'Y' if g['stable@0'] else 'N'}/{'Y' if g['stable@1e-06'] else 'N'}"
CATS=['bench','piano','sofa','car','bus','train','vessel','guitar']
qual=lambda i:(not G['SFT'][i]['stable@1e-06']) and G['LD-72'][i]['stable@0'] and G['LD-72'][i]['stable@1e-06']
rows=[];report=[]
for c in CATS:
    ids=sorted(i for i in dc if dc[i]['category_name']==c)
    q=[i for i in ids if qual(i)]
    report.append(f'{c}: {len(q)}/{len(ids)} prompts qualify (SFT unstable@1e-6, LD-72 stable@both); showing first {min(2,len(q))} by object id')
    for i in q[:2]:
        d={'GT':dc[i]['gt_bricks'],'SFT':O['SFT'][i]['output'],'LD-72':O['LD-72'][i]['output'],'M2-72':O['M2-72'][i]['output'] if i in O['M2-72'] else None}
        lab=f"{c} [{i[:8]}]\nSFT {mark(G['SFT'][i])} -> LD-72 {mark(G['LD-72'][i])}"
        rows.append((lab,dc[i]['caption'],d))
cols=['GT','SFT','LD-72','M2-72']
T='devcat SUCCESS cases: SFT unstable -> LD-72 stable (Gurobi tol0/1e-6 in row label; cell OK/float = connectivity proxy; red = floating)'
sheet(rows[:8],cols,OUT+'/success_devcat_1.png',T+'  1/2')
sheet(rows[8:],cols,OUT+'/success_devcat_2.png',T+'  2/2')
# dev131
E={x['object_id']:x for x in json.load(open(DL+'/data/eval_tablechair.json'))}
import ast
G1={'SFT':gurobi(DL+'/d131_sft/failures.json'),'LD-72':gurobi(DL+'/d131_ld72/failures.json')}
O1={m:{json.load(open(f))['object_id']:json.load(open(f)) for f in glob.glob(DL+f'/{p}/generations/*.json')} for m,p in [('SFT','d131_sft'),('LD-72','d131_ld72')]}
rows=[]
for cid,cn in [('03001627','chair'),('04379243','table')]:
    ids=sorted(i for i in E if E[i]['category_id']==cid)
    q=[i for i in ids if (not G1['SFT'][i]['stable@1e-06']) and G1['LD-72'][i]['stable@0'] and G1['LD-72'][i]['stable@1e-06']]
    report.append(f'dev131 {cn}: {len(q)}/{len(ids)} qualify; showing first {min(4,len(q))} by object id')
    for i in q[:4]:
        m=E[i]['messages']; m=ast.literal_eval(m) if isinstance(m,str) else m
        d={'GT':m[-1]['content'],'SFT':O1['SFT'][i]['output'],'LD-72':O1['LD-72'][i]['output']}
        rows.append((f"{cn} [{i[:8]}]\nSFT {mark(G1['SFT'][i])} -> LD-72 {mark(G1['LD-72'][i])}",E[i]['caption'],d))
sheet(rows,['GT','SFT','LD-72'],OUT+'/success_dev131_chair_table.png','dev131 SUCCESS cases: SFT unstable -> LD-72 stable (first 4 chairs + 4 tables that qualify, by object id; red = floating)')
open(OUT+'/success_selection.txt','w').write('\n'.join(report)+'\n');print('\n'.join(report))
