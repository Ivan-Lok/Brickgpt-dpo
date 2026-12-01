import json,re,textwrap,os,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
D='/tmp/claude-0/gal/dl/';OUT='/tmp/claude-0/gal/out/'
PAT=re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)");parse=lambda t:[tuple(map(int,m.groups())) for m in PAT.finditer(t or '')]
def vox(bs):
    g=np.zeros((20,20,40),bool)
    for h,w,x,y,z in bs:
        if z<40:g[x:x+h,y:y+w,z]=True
    return g
d=[x for x in json.load(open(D+'rft_gen.json')) if x['category_id']=='03001627']
fb={b['object_id']:b for b in json.load(open(D+'rft_failures.json'))['builds']}
V=[vox(parse(x['output'])) for x in d];n=len(V)
iou=np.array([[(V[i]&V[j]).sum()/max(1,(V[i]|V[j]).sum()) for j in range(n)] for i in range(n)])
c=max(range(n),key=lambda i:(iou[i]>.8).sum());mem=[j for j in range(n) if iou[c,j]>.8]
st=sum(bool(fb[d[j]['object_id']]['stable@0']) for j in mem); stall=sum(bool(fb[x['object_id']]['stable@0']) for x in d)
print('cluster',len(mem),'stable in cluster',st,'chairs stable',stall,'of',n)
json.dump(dict(cluster=len(mem),stable_in_cluster=st,chairs_stable=stall,n_chairs=n),open(OUT+'rft_collapse.json','w'))
sel=mem[:8]
fig=plt.figure(figsize=(12,6.6));fig.suptitle(f'RFT-nd v3_hi: {len(mem)}/51 dev131 chairs are near-copies (voxel IoU > 0.8) of one build — 8 shown with their different captions',fontsize=10.5,weight='bold')
cm=plt.get_cmap('viridis')
for k,j in enumerate(sel):
    ax=fig.add_subplot(2,4,k+1,projection='3d');bs=parse(d[j]['output']);Z=max(b[4] for b in bs)+1;S=max(20,Z)
    v=np.zeros((20,20,S),bool);fc=np.empty((20,20,S),object)
    for h,w,x,y,z in bs: v[x:x+h,y:y+w,z]=True;fc[x:x+h,y:y+w,z]=matplotlib.colors.to_hex(cm(.15+.8*z/(S-1)))
    ax.voxels(v,facecolors=fc,edgecolor='#333',linewidth=.08);ax.set_box_aspect((1,1,S/20));ax.view_init(24,-55);ax.set_axis_off()
    ax.set_title('\n'.join(textwrap.wrap(d[j]['caption'],38)[:3]),fontsize=7.3)
p=OUT+'tmp.png';fig.savefig(p,dpi=100);plt.close(fig)
im=Image.open(p).convert('RGB');im.save(OUT+'P5_rft_mode_collapse.jpg',quality=72,optimize=True);os.remove(p);print(os.path.getsize(OUT+'P5_rft_mode_collapse.jpg')//1000,'KB')
