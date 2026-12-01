import json,re,collections
exec(open('/tmp/claude-0/s/an.py').read().split('train=[')[0])
# pairs: chosen vs rejected brick dims
for f in ['final__data__train_prefix.jsonl']:
    C=collections.Counter();Rj=collections.Counter();cz=[];rz=[]
    for l in open(D+f):
        p=json.loads(l); c=parse(p['chosen_txt']); r=parse(p['rejected_txt'])
        for b in c: C[f'{b[0]}x{b[1]}']+=1
        for b in r: Rj[f'{b[0]}x{b[1]}']+=1
    nc=sum(C.values()); nr=sum(Rj.values())
    print('pairs chosen n',nc,'rejected n',nr)
    for k in ['1x1','1x2','2x1','2x2','2x6','6x2','2x4','4x2','1x8','8x1']: print(k, round(C[k]/nc,3), round(Rj[k]/nr,3))
ids=sorted(gt)
def layers(bs):
    L=collections.defaultdict(set)
    for b in bs: L[b[4]].add(b[:4])
    return L
# longest run of repeating layers (period 1 or 2)
def run(bs):
    L=layers(bs); zs=sorted(L); best=cur=0
    for z in zs:
        if (z-2 in L and L[z]==L[z-2]) or (z-1 in L and L[z]==L[z-1]): cur+=1; best=max(best,cur)
        else: cur=0
    return best
for m,dd in data.items():
    rs=[run(dd[o][1]) for o in ids if dd[o][1]]
    longs=[o for o in ids if len(dd[o][1])>1.5*len(gt[o][1])]
    print(m,'run>=6:',round(sum(r>=6 for r in rs)/len(rs),3),'run>=10:',round(sum(r>=10 for r in rs)/len(rs),3),
      'long n',len(longs),'long run>=6',sum(run(dd[o][1])>=6 for o in longs), 'max len',max(len(dd[o][1]) for o in ids))
print('--- long builds: height ratio, footprint ratio, cells/layer ratio, 1x1 share')
for m in ['sft','ep4','sftsup_ep4']:
    dd=data[m]; H=[];F=[];CL=[];one=[]
    for o in ids:
        bs=dd[o][1]; g=gt[o][1]
        if len(bs)<=1.5*len(g): continue
        c=cells(bs); cg=cells(g)
        h=len({x[2] for x in c}); hg=len({x[2] for x in cg})
        fp=len({x[:2] for x in c}); fg=len({x[:2] for x in cg})
        H.append(h/hg); F.append(fp/fg); CL.append((len(c)/h)/(len(cg)/hg)); one.append(sum(b[0]*b[1]==1 for b in bs)/len(bs))
    med=lambda v: sorted(v)[len(v)//2]
    print(m,len(H),'height',round(med(H),2),'footprint',round(med(F),2),'cells/layer',round(med(CL),2),'1x1',round(med(one),2))
