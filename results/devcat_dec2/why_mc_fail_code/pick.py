import json,sys,numpy as np
sys.path.insert(0,'/mnt/project-files/brickgpt-project/notes/devcat/sheets/cmp_m2_m272_ld72/code')
from lib import parse,feats
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from outs import seq_air,grounded_flags,M,D,gt
O={n:{json.loads(l)['object_id']:json.loads(l)['output'] for l in open(D+d+'/per_sample.jsonl')} for n,d in M.items()}
c=[]
for oid,g in gt.items():
    l=parse(O['LD-72'][oid]);m=parse(O['M1'][oid])
    if not l or not m: continue
    fl,fm=feats(l),feats(m)
    if fl['stable'] and not fm['stable']:
        flg=grounded_flags(m);air=seq_air(m)
        isl=sum(f and not a for f,a in zip(flg,air))
        hi=np.mean([b[4]>=g['gt_height']+3 for b,f in zip(m,flg) if f])
        c.append((isl,oid,g['category_name'],g['caption'][:70],g['gt_n'],g['gt_height'],fl['n'],fl['h'],fm['n'],fm['h'],fm['float'],sum(air),round(hi,2)))
c.sort(reverse=True)
print(len(c))
for x in c[:15]: print(x)
