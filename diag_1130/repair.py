import json,re,sys
sys.path.insert(0,'src')
from brickrl.connectivity_guard import components
exec(open('rend.py').read().split("import textwrap")[0])
import textwrap; wr=lambda s,n=44:'\n'.join(textwrap.wrap(s,n)[:2])
R=[json.loads(l) for l in open('e/train_prefix.jsonl')]
DIMS=[(2,6),(6,2),(2,4),(4,2),(1,8),(8,1),(1,6),(6,1),(2,2),(1,4),(4,1),(1,2),(2,1),(1,1)]
def tile(cells,z,flip,rev=False,tr=False):
    cells=set(cells); out=[]
    order=sorted(cells,key=(lambda c:(c[1],c[0])) if tr else None,reverse=rev)
    dims=sorted(DIMS,key=lambda d:(-d[0]*d[1], (d[0]>d[1])!=flip))
    for c in order:
        if c not in cells: continue
        x,y=c
        for h,w in dims:
            ox,oy=(x-h+1 if rev else x),(y-w+1 if rev else y)
            cc={(ox+i,oy+j) for i in range(h) for j in range(w)}
            if cc<=cells: out.append((h,w,ox,oy,z)); cells-=cc; break
    return out
def occ(bs,z): return {(x+i,y+j) for h,w,x,y,zz in bs if zz==z for i in range(h) for j in range(w)}
def rect(x0,x1,y0,y1): return {(x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)}
PLAN={45:[(3,rect(0,17,14,19)),(4,[(2, 6, 5, 14, 4), (2, 6, 11, 14, 4), (2, 6, 13, 14, 4), (2, 6, 15, 14, 4), (1, 6, 4, 14, 4), (1, 6, 17, 14, 4), (4, 2, 0, 14, 4), (4, 2, 0, 16, 4), (4, 2, 0, 18, 4), (4, 2, 7, 14, 4), (4, 2, 7, 16, 4), (4, 2, 7, 18, 4)])],
 129:[(4,rect(0,16,15,18)),(5,rect(0,16,14,19)),(6,rect(0,16,14,19))],
 144:[(z,rect(0,7,17,19)) for z in range(10,16)],
 166:[(7,rect(0,17,13,19)),(8,rect(0,17,13,19))],
 244:[(z,rect(0,7,17,19)) for z in range(7,16)]}
res={}
for k,plan in PLAN.items():
    r=R[k]; pb=P(r['prefix_txt']); new=[]
    for i,(z,cells) in enumerate(plan):
        if isinstance(cells,list): new+=cells; continue
        free=cells-occ(pb+new,z); best=None
        for flip in (bool(z%2),not z%2):
          for rev in (False,True):
            for tr in (False,True):
              t=tile(free,z,flip,rev,tr); fl=sum(len(c['idx']) for c in components(pb+new+t) if not c['grounded'])
              key=(fl,len(t))
              if best is None or key<best[0]: best=(key,t)
        import random as _r
        for seed in range(200):
            if best[0][0]==0: break
            _r.seed(seed); cl=list(free); _r.shuffle(cl); out=[]; rem=set(free)
            for (x,y) in cl:
                if (x,y) not in rem: continue
                for h,w in sorted(DIMS,key=lambda d:-d[0]*d[1]+_r.random()*3):
                    cc={(x+i,y+j) for i in range(h) for j in range(w)}
                    if cc<=rem: out.append((h,w,x,y,z)); rem-=cc; break
            fl=sum(len(c['idx']) for c in components(pb+new+out) if not c['grounded'])
            if (fl,len(out))<best[0]: best=((fl,len(out)),out)
        new+=best[1]
    new=sorted(new,key=lambda b:(b[4],-b[2],-b[3]))
    full=pb+new; fl=sum(len(c['idx']) for c in components(full) if not c['grounded'])
    small=sum(h*w<=2 for h,w,*_ in new)/len(new)
    res[k]=dict(caption=r['caption'],prefix_txt=r['prefix_txt'],repair_txt=''.join(f"{h}x{w} ({x},{y},{z})\n" for h,w,x,y,z in new),n=len(new),floating=fl,small=small,
                chosen_small=sum(h*w<=2 for h,w,*_ in P(r['chosen_txt']))/max(1,len(P(r['chosen_txt']))),rej_small=sum(h*w<=2 for h,w,*_ in P(r['rejected_txt']))/max(1,len(P(r['rejected_txt']))))
    print(k,'repair bricks',len(new),'floating',fl,'small %.2f'%small,'chosen small %.2f'%res[k]['chosen_small'],'rej small %.2f'%res[k]['rej_small'])
json.dump(res,open('/mnt/project-files/brickgpt-project/diag_1130/llm_repair_pilot.json','w'),indent=1)
pan=[]
for k in PLAN:
    r=R[k]; pb=P(r['prefix_txt'])
    for name,t in [('REJECTED (model, GG)',r['rejected_txt']),('CHOSEN (model, stable)',r['chosen_txt']),('CLAUDE REPAIR',res[k]['repair_txt'])]:
        c=P(t); pan.append((pb+c, f"{name} +{len(c)}"+("\n"+wr(r['caption']) if name.startswith('REJ') else ''), set(range(len(pb),len(pb)+len(c)))))
GTB=json.load(open('pilot_gt.json'))
pan2=[]
for i,k in enumerate(PLAN):
    pan2+=pan[3*i:3*i+3]; g=P(GTB[str(k)]); sm=sum(h*w<=2 for h,w,*_ in g)/len(g)
    pan2.append((g,f"GT (full build) {len(g)} bricks | small {sm:.0%}",None))
    print(k,'GT small %.2f'%sm)
pan=pan2
grid(pan,4,'E_claude_repair_pilot.png','Pilot: hand-designed repair (layer rectangles -> large staggered bricks). Blue = continuation; red = floating in prefix')
