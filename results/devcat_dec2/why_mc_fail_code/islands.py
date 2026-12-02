import json,sys,collections,numpy as np
sys.path.insert(0,'.'); from outs import seq_air,grounded_flags,M,D,gt,parse
for name,d in M.items():
    S=[json.loads(l) for l in open(D+d+'/per_sample.jsonl')]
    A=AF=NA=NAF=0; fz=[];fl_hi=0;flt=0;nb=0;builds_fl=0;fl_from_air=0;ncomp=[]
    for s in S:
        bs=parse(s['output']);
        if not bs: continue
        air=seq_air(bs);fl=grounded_flags(bs);H=max(b[4] for b in bs)+1;g=gt[s['object_id']]
        for b,a_,f_ in zip(bs,air,fl):
            if a_: A+=1;AF+=f_
            else: NA+=1;NAF+=f_
            if f_:
                flt+=1; fl_hi+= b[4]>=g['gt_height']+3
        builds_fl+=any(fl)
    print(f"{name:6s} air-placed→end floating {AF/A:.2f} (n={A}) | non-air but floating (attached to island) {NAF/NA:.3f} | floating bricks per air brick {(AF+NAF)/A:.2f} | floating bricks above GT_h+3 {fl_hi/max(flt,1):.2f}")
