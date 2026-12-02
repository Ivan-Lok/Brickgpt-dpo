import json,sys,collections,numpy as np
from outs import grounded_flags,parse
P='/mnt/project-files/brickgpt-project/notes/prefix_big/'
mc=set(json.loads(l)['pair_id'] for l in open(P+'train_mc.jsonl'))
R=collections.defaultdict(list)
for l in open(P+'train_union.jsonl'):
    r=json.loads(l);pre=parse(r['prefix_txt']);rj=parse(r['rejected_txt']);ch=parse(r['chosen_txt'])
    if not rj or not ch: continue
    s='MC' if r['pair_id'] in mc else 'CT'
    if s=='MC' and not r.get('category_name'): continue
    fl=grounded_flags(pre+rj)[len(pre):]
    flc=grounded_flags(pre+ch)[len(pre):]
    R[s].append(dict(nf=sum(fl),frac=np.mean(fl),n=len(rj),only1=sum(fl)==1,chf=sum(flc),cat=r.get('category_name') or 'ct',pid=r['pair_id'],cap=r['caption'],r0=rj[0],z=rj[0][4]))
for s,rs in R.items():
    print(s,len(rs),'rejected floating bricks med',np.median([r['nf'] for r in rs]),'mean %.1f'%np.mean([r['nf'] for r in rs]),'frac of suffix floating %.2f'%np.mean([r['frac'] for r in rs]),
     'only 1 floating brick %.2f'%np.mean([r['only1'] for r in rs]),'>=10 floating %.2f'%np.mean([r['nf']>=10 for r in rs]),'chosen floating any %.2f'%np.mean([r['chf']>0 for r in rs]))
for c in ['car','vessel','bed','train','bookshelf','sofa','bench','piano','tower']:
    rs=[r for r in R['MC'] if r['cat']==c]
    print('  ',c,len(rs),'only1 %.2f'%np.mean([r['only1'] for r in rs]),'frac %.2f'%np.mean([r['frac'] for r in rs]),'med nf',np.median([r['nf'] for r in rs]))
json.dump({k:v for k,v in R.items()},open('rjfl.json','w'),default=str)
