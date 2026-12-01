import json,sys,random,re
sys.path.insert(0,'/mnt/project-files/brickgpt-project/llm_repair')
import pipeline as pl
import numpy as np
from pipeline import P,TXT,W,describe,grid_str,occ,tile_layer,holefill,fl_count,call_llm
SYS2="""You lightly clean up a LEGO build on a 20x20 grid (x=row, y=column, z=layer, bottom-up). Bricks connect only to bricks
overlapping on layer z-1 or z+1; everything must connect down to z=0.
Goal: keep the overall shape, make it a clean sturdy build made of LARGE bricks. Rules:
1. Tabletops and seats: solid flat layer(s), no holes, unless caption says slatted/open/glass.
2. Backrests: fill enclosed holes unless the caption says slatted/open. Keep outer silhouette.
3. Keep legs and thin details as they are; keep gaps if the caption says slatted/open.
4. Change as little as possible. For layers that are already fine answer {"z":k,"keep":true}.
5. The reference stats are only loose (GT is sometimes off): do not copy it, do not exceed its height by more than 2 layers.
6. Every new cell must sit on a cell of the layer below (or be part of a rectangle that does).
Answer ONLY JSON: {"why":"<one sentence>","layers":[{"z":0,"keep":true},{"z":3,"rects":[[x0,x1,y0,y1],...]}, ...]}
Rects inclusive; for non-keep layers they are the full set of cells of that layer. Cover every layer 0..top."""
def stats(gt):
    Z=max(b[4] for b in gt)+1
    cells=[sum(h*w for h,w,x,y,z in gt if z==k) for k in range(Z)]
    xs=[x+i for h,w,x,y,z in gt for i in range(h)];ys=[y+j for h,w,x,y,z in gt for j in range(w)]
    return f"GT (loose): {len(gt)} bricks, height {Z}, bbox x{min(xs)}-{max(xs)} y{min(ys)}-{max(ys)}, cells per layer {cells}"
def refine(src,caption,gt,full_gt,rng,model='deepseek-chat'):
    pr=(f"Caption: {caption}\n\n"+(describe(gt,'GT (loose reference)') if full_gt else stats(gt))+"\n\n"+describe(src,'CURRENT BUILD to clean up')+"\nJSON only.")
    msgs=[{"role":"system","content":SYS2},{"role":"user","content":pr}]
    best=None
    for att in range(3):
        raw,_=call_llm(msgs,model,0.3)
        try:
            plan=json.loads(raw); new=[]
            Z=max(b[4] for b in src)+1; gh=max(b[4] for b in gt)+1
            for L in sorted(plan['layers'],key=lambda L:L['z']):
                z=int(L['z'])
                if z>=min(W,gh+3): continue
                if L.get('keep'): new+=[b for b in src if b[4]==z]; continue
                cells=set()
                for x0,x1,y0,y1 in L.get('rects',[]):
                    x0,x1,y0,y1=[max(0,min(W-1,int(v))) for v in (x0,x1,y0,y1)]
                    cells|={(x,y) for x in range(min(x0,x1),max(x0,x1)+1) for y in range(min(y0,y1),max(y0,y1)+1)}
                if cells: new+=tile_layer(cells,z,new,rng)
            out=new if pl.KEEP.search(caption) else pl.holefill(new,caption,rng)
            fl=fl_count(out)
        except Exception as e:
            out,fl,plan=[],99,None
        if best is None or fl<best[0]: best=(fl,out,plan,raw)
        if fl==0: break
        msgs+=[{"role":"assistant","content":raw},{"role":"user","content":f"Your plan leaves {fl} floating cells (not connected down to z=0). Fix: every rectangle must overlap supported cells of the layer below; keep legs. JSON only."}]
    return best,pr
def diff(a,b):
    A={(x+i,y+j,z) for h,w,x,y,z in a for i in range(h) for j in range(w)}
    B={(x+i,y+j,z) for h,w,x,y,z in b for i in range(h) for j in range(w)}
    return len(A^B)/max(1,len(A|B))
if __name__=='__main__':
    ev=json.load(open('/tmp/w/ev/eval_tablechair.json'))
    GT={x['object_id']:P(x['messages'][-1]['content']) for x in ev}; CAP={x['object_id']:x['caption'] for x in ev}
    F={b['object_id']:b for b in json.load(open('/tmp/w/ev/ep4_failures.json'))['builds']}
    O={}
    for l in open('/tmp/w/ev/ep4_per_sample.jsonl'):
        r=json.loads(l);O[r['object_id']]=P(r['output'])
    # triage
    def hz(bs):
        Z=max(b[4] for b in bs)+1; g=np.zeros((W,W,Z),bool)
        for h,w,x,y,z in bs: g[x:x+h,y:y+w,z]=True
        zs=int(np.argmax(g.sum((0,1)))); m=g[:,:,zs]; xs,ys=np.where(m)
        return int((~m[xs.min():xs.max()+1,ys.min():ys.max()+1]).sum())
    ok1,bad=[],[]
    for o,bs in O.items():
        gh=max(b[4] for b in GT[o])+1; h=max(b[4] for b in bs)+1
        if F[o]['stable@0'] and h<=gh+2 and len(bs)<=1.5*len(GT[o]) and not pl.KEEP.search(CAP[o]): ok1.append((hz(bs),o))
        elif len(bs)>2*len(GT[o]) or h>gh+4: bad.append((len(bs)/len(GT[o]),o))
    ok1.sort(reverse=True); bad.sort(reverse=True)
    random.seed(3)
    selB=[o for _,o in ok1[:2]]+[o for _,o in random.sample(ok1[2:],3)]
    selC=[o for _,o in bad[:5]]
    print('case1 pool',len(ok1),'case3 pool',len(bad)); sel=[]
    res={}
    for tag,ids,src_is_gt in (('b',selB,False),('c',selC,True)):
        for o in ids:
            rng=random.Random(1); src=GT[o] if src_is_gt else O[o]
            (fl,out,plan,raw),pr=refine(src,CAP[o],GT[o],src_is_gt,rng)
            res[f'{tag}_{o}']=dict(tag=tag,oid=o,caption=CAP[o],src_txt=TXT(src),gt_txt=TXT(GT[o]),ep4_txt=TXT(O[o]),repaired_txt=TXT(out),floating=fl,
                diff=round(diff(src,out),3),n_src=len(src),n_out=len(out),n_gt=len(GT[o]),small_src=round(sum(h*w<=2 for h,w,*_ in src)/len(src),2),small_out=round(sum(h*w<=2 for h,w,*_ in out)/max(1,len(out)),2),plan=plan,why=(plan or {}).get('why'))
            print(tag,o,{k:res[f'{tag}_{o}'][k] for k in ('floating','diff','n_src','n_out','n_gt','small_src','small_out')},flush=True)
    json.dump(res,open('/tmp/w/runBC/res.json','w'),indent=1)
