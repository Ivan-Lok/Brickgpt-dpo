import json,re,sys,numpy as np,statistics as S
sys.path.insert(0,'/mnt/project-files/brickgpt-project/code_snapshots')
from dev131_drift import feats,parse
R='/mnt/project-files/brickgpt-project/notes/fvb_full/train_it1_1418/'
def load(f): return [json.loads(l) for l in open(R+f)]
def sfill(pre,suf):
    # fill of suffix voxels inside the suffix's own layers' bbox
    bs=parse(suf); 
    if not bs: return None
    return feats(bs)['fill']
out=[]
for f in ['fvb_train.jsonl','fvb_heldout.jsonl']:
  for p in load(f):
    w=feats(parse(p['prefix_txt']+p['chosen_txt'])); l=feats(parse(p['prefix_txt']+p['rejected_txt']))
    out.append(dict(split=f[4:-6],id=p['pair_id'],cat='chair' if p['category']=='03001627' else 'table',cap=p['caption'],
      fw=w['fill'],fl=l['fill'],sw=sfill(p['prefix_txt'],p['chosen_txt']),sl=sfill(p['prefix_txt'],p['rejected_txt']),
      nw=p['n_w'],nl=p['n_l'],Hw=w['height'],Hl=l['height'],dw=p['d_chosen'],dl=p['d_rejected'],cf=p.get('cut_frac')))
json.dump(out,open('pairstats.json','w'))
def rep(L,name):
    d=[x['fw']-x['fl'] for x in L]; ds=[x['sw']-x['sl'] for x in L if x['sw'] is not None and x['sl'] is not None]
    print(f"{name}: n={len(L)} full-fill chosen {S.mean(x['fw'] for x in L):.3f} vs rejected {S.mean(x['fl'] for x in L):.3f}; chosen denser {sum(v>0.005 for v in d)}/{len(d)}, rejected denser {sum(v<-0.005 for v in d)}, mean diff {S.mean(d):+.3f} median {S.median(d):+.3f}; suffix-fill diff mean {S.mean(ds):+.3f} chosen-denser {sum(v>0.01 for v in ds)}/{len(ds)}; n_suffix w {S.mean(x['nw'] for x in L):.1f} l {S.mean(x['nl'] for x in L):.1f}; H w {S.mean(x['Hw'] for x in L):.1f} l {S.mean(x['Hl'] for x in L):.1f}; chosen fill>rejected+0.05: {sum(v>0.05 for v in d)}")
tr=[x for x in out if x['split']=='train']
rep(tr,'train'); rep([x for x in tr if x['cat']=='chair'],'train chairs'); rep([x for x in tr if x['cat']=='table'],'train tables'); rep([x for x in out if x['split']=='heldout'],'heldout')
print('d_chosen/d_rejected field means', S.mean(x['dw'] for x in tr), S.mean(x['dl'] for x in tr))
