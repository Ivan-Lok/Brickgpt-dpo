import json,re,random,csv,textwrap,sys,os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/tmp/claude-0/-home-user/0091cfe7-ce45-5bf8-94bc-0de78ac15fbb/scratchpad/dl/'
R='/mnt/project-files/brickgpt-project/'
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
pat=re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
P=lambda t:[tuple(map(int,m.groups())) for m in pat.finditer(t)]
arms={'ep2':'ep2','ep4':'ep4','FVB':'fvb'}
gen={a:{x['object_id']:x for x in json.load(open(D+f'{f}_generated_dataset.json'))} for a,f in arms.items()}
ids=list(gen['ep2'])
CAP={i:gen['ep2'][i]['messages'][1]['content'].split('### Input:')[-1].strip() for i in ids}
CAT={i:('chair' if gen['ep2'][i]['category_id']=='03001627' else 'table') for i in ids}
B={'GT':{i:P(gen['ep2'][i]['messages'][2]['content']) for i in ids}}
for a in arms: B[a]={i:P(gen[a][i]['output']) for i in ids}
ps={}
for a,f in [('ep2','ep2'),('ep4','ep4'),('FVB','fvb_it1_e2')]:
    ps[a]={r['object_id']:r for r in csv.DictReader(open(R+f'notes/fvb_full/dev131_fvb_it1_e2/per_sample_{f}.csv'))}
def dsg(path,arm):
    return {j['object_id']:j['score'] for j in map(json.loads,open(path)) if j['arm']==arm and j.get('seed',0)==0}
DS={'ep2':dsg(R+'dsg/results/full_both_s0.jsonl','prefix'),'ep4':dsg(R+'dsg/results/full_both_s0.jsonl','prefix_ep4'),
    'FVB':dsg(R+'dsg/results/fvb_it1_e2_both_s0.jsonl','fvb_it1_e2')}
GM={'ep2':dsg(R+'dsg/results/gemini/full_both_medium_s0.jsonl','prefix'),'ep4':dsg(R+'dsg/results/gemini/full_both_medium_s0.jsonl','prefix_ep4'),
    'FVB':dsg(R+'dsg/results/gemini/fvb_it1_e2_both_medium_s0.jsonl','fvb_it1_e2')}
for a in DS: print(a,'DS',len(DS[a]),round(np.mean(list(DS[a].values())),3),'GM',len(GM[a]),round(np.mean(list(GM[a].values())) if GM[a] else -1,3))
T=lambda s:s=='True'
def draw(ax,bs,title,col):
    ax.set_axis_off(); ax.set_title(title,fontsize=8.5,color=col,pad=0)
    if not bs: return
    Z=max(b[4] for b in bs)+1; S=max(20,Z)
    vox=np.zeros((20,20,S),bool); fc=np.empty((20,20,S),object)
    cm=plt.get_cmap('viridis')
    for (h,w,x,y,z) in bs:
        x2,y2=min(x+h,20),min(y+w,20)
        vox[x:x2,y:y2,z]=True; fc[x:x2,y:y2,z]=matplotlib.colors.to_hex(cm(0.15+0.8*z/max(S-1,1)))
    ax.voxels(vox,facecolors=fc,edgecolor='#333',linewidth=0.1)
    ax.set_box_aspect((1,1,S/20)); ax.view_init(24,-55)
def label(a,i):
    if a=='GT': return f'GT  fill {float(ps["ep2"][i]["gt_fill"]):.2f}','#222'
    r=ps[a][i]; s0,s6=T(r['stable_tol0']),T(r['stable_tol1e6'])
    st='STABLE' if s0 else ('stable@1e-6' if s6 else 'UNSTABLE')
    col='#1a7f37' if s0 else ('#b58100' if s6 else '#c62828')
    d=DS[a].get(i); g=GM[a].get(i)
    dense=' DENSE' if T(r['dense']) else ''
    return f'{a}: {st}\nfill {float(r["fill"]):.2f}{dense}\nDSG DS {d:.2f} / Gem {g:.2f}' if d is not None and g is not None else f'{a}: {st}\nfill {float(r["fill"]):.2f}{dense}',col
def sheet(sel,fn,title):
    cols=['GT','ep2','ep4','FVB']; n=len(sel)
    fig=plt.figure(figsize=(10,3.35*n+0.7))
    sf=fig.subfigures(n+1,1,height_ratios=[0.7]+[3.35]*n)
    sf[0].text(0.5,0.6,title,ha='center',fontsize=12,weight='bold')
    sf[0].text(0.5,0.1,'green=STABLE@tol0, amber=stable only @1e-6, red=UNSTABLE; colour = height; DENSE = fill > GT+0.1',ha='center',fontsize=8.5,color='#555')
    for r,i in enumerate(sel):
        s=sf[r+1]; s.suptitle(f'[{CAT[i]}] '+textwrap.shorten(CAP[i],125),fontsize=9.5,weight='bold',x=0.01,ha='left',y=0.995)
        for c,a in enumerate(cols):
            ax=s.add_subplot(1,4,c+1,projection='3d'); t,col=label(a,i); draw(ax,B[a][i],t,col)
        s.subplots_adjust(left=0,right=1,top=0.80,bottom=0,wspace=0)
    plt.savefig(OUT+fn,dpi=110); plt.close(fig); print(OUT+fn)
rng=random.Random(0)
def grp(fn):
    return [i for i in ids if fn(T(ps['ep2'][i]['stable_tol0']),T(ps['FVB'][i]['stable_tol0']))]
strata=[('A_gained','ep2 UNSTABLE -> FVB STABLE',lambda e,f:not e and f),
        ('B_lost','ep2 STABLE -> FVB UNSTABLE',lambda e,f:e and not f),
        ('C_both_stable','both STABLE (look at shape/density)',lambda e,f:e and f),
        ('D_both_unstable','both UNSTABLE',lambda e,f:not e and not f)]
picked=set(); idx={}
for k,(fn,t,f) in enumerate(strata):
    g=grp(f); ch=[i for i in g if CAT[i]=='chair']; tb=[i for i in g if CAT[i]=='table']
    rng.shuffle(ch); rng.shuffle(tb); sel=ch[:3]+tb[:3]
    if len(sel)<6: rest=[i for i in ch[3:]+tb[3:]]; sel+=rest[:6-len(sel)]
    picked|=set(sel); idx[fn]=sel
    sheet(sel,f'{k+1}_{fn}.png',f'{k+1}/5  {t}   (n in dev131 = {len(g)}; chairs {len(ch)}, tables {len(tb)})')
# densified: biggest FVB fill - GT fill where ep2 not dense, not already picked
cand=sorted([i for i in ids if i not in picked and not T(ps['ep2'][i]['dense']) and T(ps['FVB'][i]['dense'])],
            key=lambda i:-(float(ps['FVB'][i]['fill'])-float(ps['ep2'][i]['gt_fill'])))
nd=len([i for i in ids if not T(ps['ep2'][i]['dense']) and T(ps['FVB'][i]['dense'])])
sel=cand[:6]; idx['E_densified']=sel
sheet(sel,'5_E_densified.png',f'5/5  Densified: ep2 not dense -> FVB dense (largest fill jump; n={nd})')
json.dump({k:[{'id':i,'cat':CAT[i],'caption':CAP[i]} for i in v] for k,v in idx.items()},open(OUT+'index.json','w'),indent=1)
