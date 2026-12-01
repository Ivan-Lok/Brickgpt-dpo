import sys; sys.argv=["x","s3","out","s3/src"]
exec(open("code/fvb_gate.py").read().split('if __name__')[0])
import collections
F=collections.defaultdict(collections.Counter)
for pid,p in P.items():
    if pclass(pid)=="near-scratch" or (CHK[pid]["first_flagged_idx_strict"]==0 and p["type"]=="phys"): continue
    key=(p["type"],"table" if p["category"]==TABLE else "chair")
    for c in cands(pid,6):
        if c["kind"]=="orig": continue
        f=F[key]; f["sib"]+=1; f["trunc"]+=c["trunc"]; f["eos"]+=c["eos"]; f["stable"]+=c["stable"]
        f["eos&stable"]+=c["eos"] and c["stable"]
        if key[1]=="table":
            f["no_top"]+=c["shp"]["leg_frac"] is None
            f["eos&stable&P25-75"]+=c["eos"] and c["stable"] and inband(c["shp"],"p25_75")
            f["eos&stable&P10-90"]+=c["eos"] and c["stable"] and inband(c["shp"],"p10_90")
            f["P25-75 (any stability)"]+=inband(c["shp"],"p25_75")
            f["stable&P25-75 (any stop)"]+=c["stable"] and inband(c["shp"],"p25_75")
        f["rej"]+=is_rej(c,p["category"])
        f["eos&stable&dsg_known"]+= c["eos"] and c["stable"] and c["dsg"] is not None
        f["eos&stable&dsg_pass"]+= c["eos"] and c["stable"] and c["dsg"] is True
for k,v in F.items(): print(k,dict(v))
# phys stable_strict rate by prefix class, siblings
G=collections.defaultdict(collections.Counter)
for pid,p in P.items():
    for c in cands(pid,6):
        if c["kind"]=="sib": g=G[(p["type"],pclass(pid))]; g["n"]+=1; g["stable"]+=c["stable"]; g["eos"]+=c["eos"]; g["trunc"]+=c["trunc"]
for k,v in sorted(G.items()): print(k,dict(v), round(v["stable"]/v["n"],2))
