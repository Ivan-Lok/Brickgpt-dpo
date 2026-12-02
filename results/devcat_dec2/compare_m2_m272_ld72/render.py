import sys,os,numpy as np,hashlib
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colormaps
from lib import parse,feats
PAL=colormaps['tab20'].colors
def cell(bs,ax,title,tcolor='k'):
    ax.set_axis_off()
    if not bs:
        ax.text2D(.5,.5,'(none)',transform=ax.transAxes,ha='center');ax.set_title(title,fontsize=7,color=tcolor);return
    f=feats(bs)
    H=max(b[4] for b in bs)+1; H=max(H,8)
    vox=np.zeros((20,20,H),bool);col=np.empty((20,20,H),object)
    # floating marking
    import collections
    cells={}
    for i,(w,d,x,y,z) in enumerate(bs):
        for a in range(x,min(x+w,20)):
            for b in range(y,min(y+d,20)): cells[(a,b,z)]=i
    adj=collections.defaultdict(set)
    for (a,b,z),i in cells.items():
        j=cells.get((a,b,z+1))
        if j is not None and j!=i: adj[i].add(j);adj[j].add(i)
    seen=set(i for i,bb in enumerate(bs) if bb[4]==0);st=list(seen)
    while st:
        i=st.pop()
        for j in adj[i]:
            if j not in seen: seen.add(j);st.append(j)
    for (a,b,z),i in cells.items():
        if z>=H: continue
        vox[a,b,z]=True
        if i not in seen: col[a,b,z]=(0.9,0.05,0.05,1)
        else:
            c=PAL[(i*7)%20]; col[a,b,z]=(c[0]*.85+.1,c[1]*.85+.1,c[2]*.85+.1,1)
    ax.voxels(vox,facecolors=col,edgecolor=(0,0,0,.25),linewidth=.2)
    ax.set_xlim(0,20);ax.set_ylim(0,20);ax.set_zlim(0,max(H,20))
    ax.set_box_aspect((1,1,max(H,20)/20))
    ax.view_init(elev=22,azim=-55)
    st='OK' if f['stable'] else f"float {f['float']}"
    ax.set_title(f"{title}\nn={f['n']} h={f['h']} {st}",fontsize=7,color=tcolor if f['stable'] else 'firebrick')
