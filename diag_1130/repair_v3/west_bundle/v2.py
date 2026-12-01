"""Repair v2 (SPEC_v2.md). AI-generated 2026-11-30, declare in AI_USE_LOG. usage: python3 v2.py <outdir> [seed] [n]
steps: render -> judge(flash vision) -> plan(flash) -> tile -> score; Gurobi is run afterwards (batched) by gurobi_step()."""
import os,json,sys,os,io,re,random,time,base64,inspect,urllib.request
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'llm_repair'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import pipeline as pl
from pipeline import P,TXT,W,describe,occ,fl_count,KEEP
from brickrl.connectivity_guard import components
src=inspect.getsource(pl.tile_layer).replace('range(60)','range(15)'); exec(src,pl.__dict__)  # 15 random tries
MODEL='deepseek-flash'
NPLAN=4
pal=['#bfc5cc','#9aa3ad','#d4d8dc','#aab2ba','#c9ced3']
def render_png(args):
    bs,view=args
    g={i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z=max(b[4] for b in bs)+1;S=max(20,Z);vox=np.zeros((20,20,S),bool);col=np.empty((20,20,S),object)
    for k,(h,w,x,y,z) in enumerate(bs):
        vox[x:x+h,y:y+w,z]=True;col[x:x+h,y:y+w,z]=pal[k%5] if k in g else '#e0453a'
    fig=plt.figure(figsize=(3,3));ax=fig.add_subplot(projection='3d');ax.set_axis_off()
    ax.voxels(vox,facecolors=col,edgecolor='#444',linewidth=0.12);ax.set_box_aspect((1,1,S/20));ax.view_init(22,view)
    b=io.BytesIO();fig.savefig(b,dpi=70,format='png');plt.close(fig);return base64.b64encode(b.getvalue()).decode()
def llm(messages,max_tokens=8000,json_mode=False,model=MODEL,temp=None):
    key=os.environ['DEEPSEEK_API_KEY'];d=dict(model=model,messages=messages,max_tokens=max_tokens)
    if temp is not None: d['temperature']=temp
    if json_mode: d['response_format']={'type':'json_object'}
    req=urllib.request.Request("https://api.deepseek.com/chat/completions",data=json.dumps(d).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
    for a in range(3):
        try: return json.load(urllib.request.urlopen(req,timeout=280))['choices'][0]['message']['content'] or ''
        except Exception as e: err=e;time.sleep(3)
    raise RuntimeError(err)
def stats(gt):
    Z=max(b[4] for b in gt)+1;xs=[x+i for h,w,x,y,z in gt for i in range(h)];ys=[y+j for h,w,x,y,z in gt for j in range(w)]
    return f"GT: {len(gt)} bricks, height {Z} layers, bbox x{min(xs)}-{max(xs)} y{min(ys)}-{max(ys)}"
def cellset(bs): return {(x+i,y+j,z) for h,w,x,y,z in bs for i in range(h) for j in range(w)}
def metrics(bs,gt,orig,caption):
    Z=max(b[4] for b in bs)+1;g=np.zeros((W,W,Z),bool)
    for h,w,x,y,z in bs: g[x:x+h,y:y+w,z]=True
    zs=int(np.argmax(g.sum((0,1))));m=g[:,:,zs];xs,ys=np.where(m)
    holes=float((~m[xs.min():xs.max()+1,ys.min():ys.max()+1]).mean());flat=1-holes
    back=None
    if re.search(r'chair|sofa|bench|stool',caption,re.I) and Z-zs>=3:
        ious=[];
        for z in range(zs+1,Z-1):
            a,b=g[:,:,z],g[:,:,z+1]
            if a.sum() and b.sum(): ious.append((a&b).sum()/(a|b).sum())
        back=float(np.mean(ious)) if ious else None
    small=sum(h*w<=2 for h,w,*_ in bs)/len(bs);gh=max(b[4] for b in gt)+1
    hdev=min(1,abs(Z-gh)/gh);ndev=min(1,abs(len(bs)/len(gt)-1))
    A,B=cellset(bs),cellset(orig);edit=len(A^B)/len(A|B)
    terms=[flat]+([back] if back is not None else [])+[1-small,1-hdev,1-ndev,1-edit]
    return dict(flat=round(flat,3),back=None if back is None else round(back,3),small=round(small,3),hdev=round(hdev,3),ndev=round(ndev,3),edit=round(edit,3),score=round(float(np.mean(terms)),3))
OBJ="""OBJECTIVE (your build is scored by code; priority in this order):
HARD: every brick connected down to z=0 (bricks connect only to overlapping bricks on layer z-1/z+1), physically stable, in the 20x20 grid, height <= GT height + 2.
SOFT (higher is better): flat solid tabletops/seats (few holes) and consistent backrest layers; FEW small bricks (1x1/1x2/2x1) -> use large bricks; size close to GT (height and brick count);
SMALL EDIT: change as few cells as possible from the model's build (keep layers that are fine). Keep legs and silhouette; keep gaps only if the caption says slatted/open."""
def run_case(k,R,GT,imgs):
    r=R[k];gt=GT[r['uid']];pb=P(r['prefix_txt']);full=pb+P(r['rejected_txt']);cap=r['caption'];rng=random.Random(k);t0=time.time();log={}
    cont=[{"type":"text","text":f"Caption: {cap}\n{stats(gt)}\nImages 1-2: GT (two angles). Images 3-4: the model's build (two angles, red = floating/disconnected parts).\nGT may be imperfect; use it only for size and part layout, do not copy it. In at most 8 lines: which layers (z) are wrong and what should they become to match the caption?"}]
    for im in imgs: cont.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+im}})
    judge=llm([{"role":"user","content":cont}],max_tokens=8000);log['t_judge']=round(time.time()-t0,1)
    Z=max(b[4] for b in full)+1
    prompt=(f"Caption: {cap}\n{stats(gt)}\n\n{OBJ}\n\nA reviewer's notes on the model's build:\n{judge[:1500]}\n\n"+describe(full,"MODEL BUILD (20x20 grid, x=row y=col, layers 0..%d)"%(Z-1))+
            '\nAnswer ONLY JSON: {"why":"...","layers":[{"z":k,"keep":true}|{"z":k,"rects":[[x0,x1,y0,y1],...]}, ...]} covering EVERY layer 0..top. rects (inclusive) are the full set of cells of that layer. Rects must overlap supported cells below.')
    def one(si):
        rg=random.Random(k*100+si);msgs=[{"role":"system","content":"You repair LEGO builds by planning per-layer rectangles. Output JSON only."},{"role":"user","content":prompt}];best=None
        for att in range(2):
            raw=llm(msgs,max_tokens=6000,json_mode=True,model='deepseek-chat',temp=0.3+0.25*si)
            try:
                m=re.search(r'\{.*\}',raw,re.S);plan=json.loads(m.group(0));new=[];gh=max(b[4] for b in gt)+1
                for L in sorted(plan['layers'],key=lambda L:L['z']):
                    z=int(L['z'])
                    if z>=min(W,gh+3): continue
                    if L.get('keep'): new+=[b for b in full if b[4]==z];continue
                    cells=set()
                    for x0,x1,y0,y1 in L.get('rects',[]):
                        x0,x1,y0,y1=[max(0,min(W-1,int(v))) for v in (x0,x1,y0,y1)];cells|={(x,y) for x in range(min(x0,x1),max(x0,x1)+1) for y in range(min(y0,y1),max(y0,y1)+1)}
                    if cells: new+=pl.tile_layer(cells,z,new,rg)
                out=new if KEEP.search(cap) else pl.holefill(new,cap,rg);fl=fl_count(out)
            except Exception as e: out,fl,plan=[],99,None
            if out and (best is None or fl<best[0]): best=(fl,out,plan,raw)
            if fl==0: break
            msgs+=[{"role":"assistant","content":raw},{"role":"user","content":f"Your plan leaves {fl} floating cells. Fix connectivity (rects must overlap supported cells of the layer below; keep legs). JSON only."}]
        return best
    with ThreadPoolExecutor(NPLAN) as ex: cands=[c for c in ex.map(one,range(NPLAN)) if c]
    atts=NPLAN
    # candidates ranked: floating, then objective score
    cd=[]
    for fl,out,plan,raw in cands:
        mm=metrics(out,gt,full,cap);cd.append((fl,-mm['score'],out,plan,raw,mm))
    cd.sort(key=lambda c:(c[0],c[1]));best=(cd[0][0],cd[0][2],cd[0][3],cd[0][4]) if cd else None
    log['alts']=[dict(floating=c[0],score=c[5]['score'],txt=TXT(c[2])) for c in cd]
    fl,out,plan,raw=best if best else (99,[],None,'')
    log.update(t_total=round(time.time()-t0,1),attempts=atts)
    return dict(id=k,uid=r['uid'],caption=cap,judge=judge,plan=plan,floating=fl,gt_txt=TXT(gt),orig_txt=TXT(full),repair_txt=TXT(out),n_prefix=len(pb),
                m_orig=metrics(full,gt,full,cap),m_rep=metrics(out,gt,full,cap) if out else None,log=log)
if __name__=='__main__':
    od=sys.argv[1];seed=int(sys.argv[2]) if len(sys.argv)>2 else 0;n=int(sys.argv[3]) if len(sys.argv)>3 else 10;os.makedirs(od,exist_ok=True)
    H='/mnt/project-files/brickgpt-project/llm_repair/'
    R=[json.loads(l) for l in open(H+'train_prefix.jsonl')];GT={u:P(t) for u,t in json.load(open(H+'gt_by_uid.json')).items()}
    ids=random.Random(seed).sample(range(len(R)),n);T=time.time();print('ids',ids)
    jobs=[]
    for k in ids:
        r=R[k];gt=GT[r['uid']];full=P(r['prefix_txt'])+P(r['rejected_txt']);jobs+=[(gt,-55),(gt,35),(full,-55),(full,35)]
    with ProcessPoolExecutor(4) as ex: ims=list(ex.map(render_png,jobs))
    print('render',round(time.time()-T,1),flush=True)
    with ThreadPoolExecutor(n) as ex: res=list(ex.map(lambda a:run_case(a[1],R,GT,ims[a[0]*4:a[0]*4+4]),enumerate(ids)))
    print('llm done',round(time.time()-T,1),flush=True)
    json.dump(res,open(od+'/res.json','w'),indent=1)
    cases={f"v2_{r['id']}":dict(prefix_txt='',rejected_txt=r['orig_txt'],chosen_txt='',repair_txt=r['repair_txt']) for r in res}
    json.dump(cases,open(od+'/cases.json','w'))
    for r in res: print(r['id'],'float',r['floating'],r['log'],r['m_orig']['score'],'->',r['m_rep'] and r['m_rep']['score'])
