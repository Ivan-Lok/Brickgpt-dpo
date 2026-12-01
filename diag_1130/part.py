import json,re,statistics as st,numpy as np
exec(open('met.py').read().split("arms={'GT':GT}")[0])
CAT={x['object_id']:x['category_id'] for x in ev}
def part(bs):
    if not bs: return None
    Z=max(b[4] for b in bs)+1; g=np.zeros((20,20,Z),bool)
    for h,w,x,y,z in bs: g[x:x+h,y:y+w,z]=True
    area=g.sum((0,1)); zs=int(np.argmax(area))           # seat / tabletop = biggest layer
    L=g[:,:,zs]; xs,ys=np.where(L); bb=(xs.max()-xs.min()+1)*(ys.max()-ys.min()+1)
    holes=1-L.sum()/bb                                   # empty cells inside the top's bounding box
    # interior holes only (cells with all 4 neighbours filled)
    up=g[:,:,zs+1:]                                      # backrest / stuff above
    cons=[ (up[:,:,k]&up[:,:,k+1]).sum()/max(1,(up[:,:,k]|up[:,:,k+1]).sum()) for k in range(up.shape[2]-1) if up[:,:,k].any()]
    return dict(top_holes=holes, above_layers=up.shape[2], back_consist=st.mean(cons) if cons else np.nan)
arms={'GT':GT}
for a in ['sft','sftsup','prefix','ep4']: arms[a]=outs(a)
for cat,name in [('04379243','table'),('03001627','chair')]:
    ids=[i for i in GT if CAT[i]==cat]; print(f'== {name} n={len(ids)}')
    for a,O in arms.items():
        M=[part(O.get(i,[])) for i in ids]; M=[m for m in M if m]
        bc=[m['back_consist'] for m in M if not np.isnan(m['back_consist'])]
        print(f"{a:8s} top/seat holes {st.mean(m['top_holes'] for m in M):.3f}   layers above top {st.mean(m['above_layers'] for m in M):5.1f}   above-top layer consistency {st.mean(bc):.3f}")
