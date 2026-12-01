import json,random,textwrap,sys,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
sys.path.insert(0,'/mnt/project-files/brickgpt-project/code_snapshots')
from dev131_drift import parse
R='/mnt/project-files/brickgpt-project/notes/fvb_full/train_it1_1418/'
P={json.loads(l)['pair_id']:json.loads(l) for l in open(R+'fvb_train.jsonl')}
st={x['id']:x for x in json.load(open('pairstats.json')) if x['split']=='train'}
OUT=sys.argv[1]
def draw(ax,pre,suf,title,col):
    ax.set_axis_off(); ax.set_title(title,fontsize=9,color=col,pad=0)
    bs=[(b,0) for b in parse(pre)]+[(b,1) for b in parse(suf)]
    Z=max(b[4] for b,_ in bs)+1; S=max(20,Z)
    v=np.zeros((20,20,S),bool); fc=np.empty((20,20,S),object)
    for (h,w,x,y,z),k in bs:
        v[x:x+h,y:y+w,z]=True; fc[x:x+h,y:y+w,z]='#c9ccd1' if k==0 else ('#2e9d55' if col=='#1a7f37' else '#d9534f')
    ax.voxels(v,facecolors=fc,edgecolor='#333',linewidth=0.1); ax.set_box_aspect((1,1,S/20)); ax.view_init(24,-55)
def sheet(sel,fn,title):
    n=len(sel); fig=plt.figure(figsize=(7.5,3.3*n+0.8))
    sf=fig.subfigures(n+1,1,height_ratios=[0.8]+[3.3]*n)
    sf[0].text(0.5,0.6,title,ha='center',fontsize=11.5,weight='bold')
    sf[0].text(0.5,0.15,'grey = shared prefix (from ep2, cut at first instability); green = chosen (stable) suffix; red = rejected suffix\nfill = voxels / bounding-box volume of the full build',ha='center',fontsize=8,color='#555')
    for r,(pid,why) in enumerate(sel):
        p=P[pid]; s=st[pid]; f=sf[r+1]
        f.suptitle(f"[{s['cat']}] {textwrap.shorten(p['caption'],80)}\n{why}",fontsize=8.5,weight='bold',x=0.01,ha='left',y=0.995)
        a=f.add_subplot(1,2,1,projection='3d'); draw(a,p['prefix_txt'],p['chosen_txt'],f"CHOSEN  fill {s['fw']:.2f}  (+{s['nw']} bricks)",'#1a7f37')
        b=f.add_subplot(1,2,2,projection='3d'); draw(b,p['prefix_txt'],p['rejected_txt'],f"REJECTED  fill {s['fl']:.2f}  (+{s['nl']} bricks)",'#c62828')
        f.subplots_adjust(left=0,right=1,top=0.80,bottom=0,wspace=0)
    plt.savefig(OUT+fn,dpi=110); plt.close(fig); print(OUT+fn)
rng=random.Random(0); L=list(st.values())
d=lambda x:x['fw']-x['fl']
big=sorted(L,key=lambda x:-d(x))
selA=[]
for c in ['table','chair']:
    selA+=[(x['id'],f"chosen much denser (fill +{d(x):.2f})") for x in [y for y in big if y['cat']==c][:2]]
mid=[x for x in L if 0.01<d(x)<0.05]; rng.shuffle(mid)
mt=[x for x in mid if x['cat']=='table'][:2]; mc=[x for x in mid if x['cat']=='chair'][:2]
selA+=[(x['id'],f"typical pair (fill +{d(x):.2f})") for x in mt+mc]
neg=[x for x in L if d(x)<-0.02]; rng.shuffle(neg)
selB=[(x['id'],f"rejected denser (fill {d(x):+.2f}) - minority case") for x in ([y for y in neg if y['cat']=='table'][:1]+[y for y in neg if y['cat']=='chair'][:1])]
rnd=[x for x in L if x['id'] not in {i for i,_ in selA+selB}]; rng.shuffle(rnd)
selB+=[(x['id'],f"random pair (fill {d(x):+.2f})") for x in rnd[:4]]
sheet(selA,'P1_pairs_denser.png','FVB train pairs 1/2: chosen denser (strong + typical)')
sheet(selB,'P2_pairs_other.png','FVB train pairs 2/2: rejected-denser + random pairs')
