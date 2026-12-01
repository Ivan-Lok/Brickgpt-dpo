import json,re,collections,math,random,sys
D='/tmp/claude-0/d/'
R=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
def parse(t): return [tuple(map(int,m)) for m in R.findall(t or '')]
def cells(bs):
    c=set()
    for h,w,x,y,z in bs:
        for i in range(h):
            for j in range(w): c.add((x+i,y+j,z))
    return c
models=['sft','ep2','ep3','ep4','sftsup_ep4','sft_support','local_m5','shape_ep8']
data={}
for m in models:
    d=json.load(open(D+m+'__generated_dataset.json'))
    data[m]={x['object_id']:(x['caption'],parse(x['output']),x['category_id']) for x in d}
gt={x['object_id']:(x['caption'],parse(x['messages'][-1]['content']),x['category_id']) for x in json.load(open(D+'ep4__generated_dataset.json'))}
data={'GT':gt,**data}
fail={}
for m in models:
    f=json.load(open(D+m+'__failures.json'))
    fail[m]=f
train=[parse(json.loads(l)['chosen_txt']) for l in open(D+'gt_sft_train.jsonl')]
trainC=[cells(b) for b in train]
def jac(a,b): return len(a&b)/max(1,len(a|b))
def layers(bs):
    L=collections.defaultdict(set)
    for b in bs: L[b[4]].add(b[:4])
    return L
out={}
ids=sorted(gt)
for m,dd in data.items():
    S=collections.Counter(); n=0; rep2=rep1=nl=0; slab=0;slabL=0; fills=[]; minx0=0; sym=[];lens=[];ratio=[]
    origin=collections.Counter(); first=collections.Counter(); nnTrain=[]; nnEval=[]; maxper=[]
    for oid in ids:
        cap,bs,cat=dd[oid]
        if not bs: continue
        for b in bs: S[f'{b[0]}x{b[1]}']+=1
        n+=len(bs); lens.append(len(bs)); ratio.append(len(bs)/len(gt[oid][1]))
        L=layers(bs); zs=sorted(L)
        for z in zs:
            nl+=1
            if z-1 in L and L[z]==L[z-1]: rep1+=1
            if z-2 in L and L[z]==L[z-2]: rep2+=1
        C=cells(bs)
        xs=[c[0] for c in C]; ys=[c[1] for c in C]; zz=[c[2] for c in C]
        vol=(max(xs)-min(xs)+1)*(max(ys)-min(ys)+1)*(max(zz)-min(zz)+1)
        fills.append(len(C)/vol)
        # slab layer: layer cells fill >=90% of layer bbox and >=30 cells
        for z in zs:
            lc=[c for c in C if c[2]==z]
            lx=[c[0] for c in lc]; ly=[c[1] for c in lc]
            a=(max(lx)-min(lx)+1)*(max(ly)-min(ly)+1)
            slabL+=1
            if len(lc)>=30 and len(lc)/a>=0.9: slab+=1
        if min(xs)==0 and min(ys)==0: minx0+=1
        # mirror symmetry across x and y center (max of the two)
        cx=max(xs)+min(xs); cy=max(ys)+min(ys)
        s1=sum((cx-c[0],c[1],c[2]) in C for c in C)/len(C); s2=sum((c[0],cy-c[1],c[2]) in C for c in C)/len(C)
        sym.append(max(s1,s2))
        first[bs[0]]+=1
        nnTrain.append(max(jac(C,t) for t in trainC))
        nnEval.append(max(jac(C,cells(gt[o][1])) for o in ids if o!=oid))
    k=len(lens)
    top=S.most_common()
    ent=-sum(v/n*math.log2(v/n) for _,v in top)
    out[m]=dict(n=k,mean_len=sum(lens)/k,long15=sum(r>1.5 for r in ratio)/k,ent=ent,
      top3=[(a,round(v/n,3)) for a,v in top[:3]], share2x2=S['2x2']/n, share1x1=S['1x1']/n,
      big=sum(v for a,v in S.items() if a in('2x6','6x2','2x4','4x2','1x8','8x1'))/n,
      rep_prev_layer=rep1/nl, rep_layer_minus2=rep2/nl, slab_layers=slab/slabL, fill=sum(fills)/k,
      origin00=minx0/k, sym=sum(sym)/k, top_first=first.most_common(1)[0], first_distinct=len(first),
      nnTrain=sum(nnTrain)/k, nnTrain_hi=sum(v>=.5 for v in nnTrain)/k, nnEval=sum(nnEval)/k, nnEval_hi=sum(v>=.5 for v in nnEval)/k)
json.dump(out,open('/tmp/claude-0/s/metrics.json','w'),indent=1)
for m,v in out.items(): print(m, {k:(round(x,3) if isinstance(x,float) else x) for k,x in v.items()})
