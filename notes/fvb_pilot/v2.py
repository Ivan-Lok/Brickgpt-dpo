import sys, json, math, collections
MAXJ_LIST=(4,6)
sys.argv = ["x", "s3", "out", "s3/src"]
exec(open("code/fvb_gate.py").read().split('if __name__')[0])
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
a_lo,a_hi,c_lo,c_hi = BAND["p25_75"]
def dist(c, cat):
    if cat != TABLE: return 0.0
    s = c["shp"]
    if s["leg_frac"] is None: return 1.0     # no detectable top -> max-ish distance
    dx = max(a_lo - s["leg_frac"], 0, s["leg_frac"] - a_hi); dy = max(c_lo - s["aspect"], 0, s["aspect"] - c_hi)
    return min(1.0, math.hypot(dx, dy))
# coverage check
miss = collections.Counter()
for pid,p in P.items():
    for c in cands(pid,6):
        if c["stable"] and c["eos"] and c["dsg"] is None: miss[(p["category"][-3:], c["kind"])] += 1
print("stable&eos candidates WITHOUT dsg:", dict(miss))
def okd(c): return c["stable"] and c["eos"] and c["dsg"] is True
def pairs_v2(maxj, ratio=True):
    out=[]
    for pid,p in P.items():
        cs=cands(pid,maxj); cat=p["category"]
        for c in cs: c["d"]=dist(c,cat)
        ch=[c for c in cs if okd(c)]
        if p["type"]=="phys":
            rj=[c for c in cs if (not c["stable"] and c["eos"]) or c["trunc"]]
            okp=lambda a,b: a["d"]<=b["d"]+0.02
        else:
            rj=[c for c in cs if c["stable"] and c["eos"] and c["dsg"] is True and not inband(c["shp"],"p10_90")]
            okp=lambda a,b: a["d"]<=0.7*b["d"]
        el=sorted(((abs(math.log(a["n_full"]/b["n_full"])),a["sid"],b["sid"],a,b) for a in ch for b in rj if a is not b and okp(a,b) and (not ratio or .8<=a["n_full"]/b["n_full"]<=1.25)),key=lambda x:x[:3])
        used=set();k=0
        for _,_,_,a,b in el:
            if a["sid"] in used or b["sid"] in used: continue
            out.append((pid,a,b)); used|={a["sid"],b["sid"]}; k+=1
            if k==2: break
    return out
def probe(prs):
    if len(prs)<6: return "n<6"
    g=np.array([hash(p)%10**6 for p,_,_ in prs]); res={}
    for fn,f in {"tok":lambda a,b:a["tok_suffix"]-b["tok_suffix"],"bricks":lambda a,b:a["n_full"]-b["n_full"],"height":lambda a,b:a["H"]-b["H"]}.items():
        d=np.array([f(a,b) for _,a,b in prs],float); sd=d.std() or 1
        X=np.concatenate([d,-d])[:,None]/sd; y=np.concatenate([np.ones(len(d)),np.zeros(len(d))]); gg=np.concatenate([g,g]); acc=[]
        for tr,te in GroupKFold(min(5,len(set(g)))).split(X,y,gg): acc.append((LogisticRegression(fit_intercept=False).fit(X[tr],y[tr]).predict(X[te])==y[te]).mean())
        res[fn]=round(float(np.mean(acc)),2)
    return res
valid=lambda pid: pclass(pid)!="near-scratch" and not (CHK[pid]["first_flagged_idx_strict"]==0 and P[pid]["type"]=="phys")
R={}
for maxj in MAXJ_LIST:
  for ratio in (True,False):
    allp=[x for x in pairs_v2(maxj,ratio) if valid(x[0])]
    for scope in ("all valid","clean-prefix only"):
        pr=[x for x in allp if scope=="all valid" or pclass(x[0])=="clean"]
        cuts=[pid for pid in P if valid(pid) and (scope=="all valid" or pclass(pid)=="clean")]
        row={"cuts_total":len(cuts),"pairs":len(pr),"pairs_per_boxh":round(len(pr)/BOX_H,1),"rej_trunc_share":round(sum(b["trunc"] for _,_,b in pr)/max(1,len(pr)),2)}
        for ty in ("phys","shape"):
            for cat in ("03001627",TABLE):
                if ty=="shape" and cat=="03001627": continue
                cc=[pid for pid in cuts if P[pid]["type"]==ty and P[pid]["category"]==cat]
                row[f"{ty}/{'chair' if cat!=TABLE else 'table'}"]=f"{len({p for p,_,_ in pr if p in cc})}/{len(cc)} cuts, {sum(1 for p,_,_ in pr if p in cc)} pairs"
        caps={P[p]["source_prefix_id"] for p,_,_ in pr if P[p]["type"]=="shape"}; row["shape_captions_with_pair"]=f"{len(caps)}/10"
        row["mean_d_chosen"]=round(float(np.mean([a["d"] for _,a,_ in pr])),3) if pr else None; row["mean_d_rejected"]=round(float(np.mean([b["d"] for _,_,b in pr])),3) if pr else None
        tb=[x for x in pr if P[x[0]]["category"]==TABLE]; row["table_pairs_mean_d(ch/rej)"]=(round(float(np.mean([a["d"] for _,a,_ in tb])),3),round(float(np.mean([b["d"] for _,_,b in tb])),3)) if tb else None
        row["probe_cv_acc"]=probe(pr)
        R[f"j<{maxj}|ratio={ratio}|{scope}"]=row
        if maxj==4 and ratio and scope=="all valid":
            L=[]
            for i,(pid,a,b) in enumerate(pr):
                p=P[pid]; L.append(dict(pair_id=f"fvb2_{pid}_{i}",uid=p["uid"],variant="prefix",pair_kind="FVBv2_"+p["type"],caption=p["caption"],prefix_txt=p["prefix_txt"],chosen_txt=a["suffix_txt"],rejected_txt=b["suffix_txt"],chosen_eos=a["eos"],rejected_eos=b["eos"],n_w=a["n_suffix"],n_l=b["n_suffix"],prefix_len=p["prefix_len"],sample_id=a["sid"],rejected_sample_id=b["sid"],cut_id=p["cut_id"],category=p["category"],cut_type=p["type"],prefix_class=pclass(pid),rejected_truncated=b["trunc"],rejected_stop=b["stop"],d_chosen=a["d"],d_rejected=b["d"],chosen_dsg_score=a["dsg_score"],brick_ratio_full=round(a["n_full"]/b["n_full"],3)))
            open("pilot_out/fvb_pilot_pairs_v2_j4.jsonl","w").write("\n".join(json.dumps(x) for x in L)+"\n")
json.dump(R,open("pilot_out/v2_relative.json","w"),indent=1)
for k,v in R.items(): print(k,json.dumps(v))
