import sys; sys.argv=["x","."]
exec(open("code/pilot2.py").read().split('if __name__')[0])
V2=pairs("v2")
tb=[x for x in V2 if cat_name(x[0])=="table"]
for nm,sel in (("all table pairs",tb),("phys table",[x for x in tb if P[x[0]]["type"]=="phys"]),("shape table",[x for x in tb if P[x[0]]["type"]=="shape"])):
    print(nm,len(sel),"mean d ch/rej",round(np.mean([a["d"] for _,a,_ in sel]),3) if sel else None, round(np.mean([b["d"] for _,_,b in sel]),3) if sel else None,
      "H ch/rej",round(np.mean([a["H"] for _,a,_ in sel]),1) if sel else None, round(np.mean([b["H"] for _,_,b in sel]),1) if sel else None, "rej in P10-90:",sum(inband(b["shp"],B10) for _,_,b in sel))
for nm,sel in (("chair",[x for x in V2 if cat_name(x[0])=="chair"]),("table",tb)): print("probe",nm,len(sel),probe(sel))
for pool in ("chairs","tables"):
    ss=[c for pid in P if P[pid]["pool"]==pool for c in cands(pid) if c["kind"]=="sib"]
    print(pool,"trunc incl near-scratch",round(sum(c["trunc"] for c in ss)/len(ss),3),len(ss))
print("rejected types", collections.Counter(("unstable" if not b["stable"] else "trunc") for _,_,b in V2))
print("shape pair:", [(P[p]["cut_kind"],P[p]["caption"][:40]) for p,_,_ in V2 if P[p]["type"]=="shape"])
print("shape cuts eos&stable&dsg per cut:", collections.Counter(len([c for c in cands(p) if c['stable'] and c['eos'] and c['dsg'] is True]) for p in P if P[p]['type']=='shape'))
print("dsg fail among sib eos&stable:",{n:(sum(1 for pid in P if cat_name(pid)==n for c in cands(pid) if c['kind']=='sib' and c['stable'] and c['eos'] and c['dsg'] is False),sum(1 for pid in P if cat_name(pid)==n for c in cands(pid) if c['kind']=='sib' and c['stable'] and c['eos'])) for n in('chair','table')})
print("shape cut details:", [(P[p]["cut_kind"], pclass(p), sum(c['stable'] and c['eos'] for c in cands(p)), sum(inband(c['shp'],B10) for c in cands(p))) for p in P if P[p]['type']=='shape'])
