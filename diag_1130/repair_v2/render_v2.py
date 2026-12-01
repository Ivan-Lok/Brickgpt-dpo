"""usage: python3 render_v2.py <run dir with res.json + gurobi.json> -> diag_1130/S_v2_compare.png + <run>/final.json (AI-generated 2026-11-30)"""
import json,sys,textwrap
sys.path.insert(0,'/mnt/project-files/brickgpt-project/diag_1130/repair_v2')
from v2 import *
run=sys.argv[1];res=json.load(open(run+'/res.json'));G=json.load(open(run+'/gurobi.json'))
def draw(ax,bs,title,hl=set()):
    ax.set_axis_off();ax.set_title(title,fontsize=7)
    if not bs: return
    g={i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z=max(b[4] for b in bs)+1;S=max(20,Z);vox=np.zeros((20,20,S),bool);col=np.empty((20,20,S),object)
    for k,(h,w,x,y,z) in enumerate(bs):
        vox[x:x+h,y:y+w,z]=True;col[x:x+h,y:y+w,z]=('#1f6fe0' if k in hl else pal[k%5]) if k in g else '#e0453a'
    ax.voxels(vox,facecolors=col,edgecolor='#444',linewidth=0.12);ax.set_box_aspect((1,1,S/20));ax.view_init(22,-55)
fin=[];fig=plt.figure(figsize=(13,3.1*len(res)+0.7))
for i,r in enumerate(res):
    alts=r['log']['alts'];gt=P(r['gt_txt']);orig=P(r['orig_txt'])
    for j,a in enumerate(alts):
        g=G.get(f"{r['id']}_{j}",{}).get('repair');a['stable']=bool(g and g['stable']);a['max_score']=g and g['max_score']
    ok=[a for a in alts if a['stable'] and a['floating']==0]
    pick=max(ok,key=lambda a:a['score']) if ok else (min(alts,key=lambda a:(a['floating'],-a['score'])) if alts else None)
    go=G.get(f"{r['id']}_0",{}).get('rejected')
    rep=P(pick['txt']) if pick else [];mm=metrics(rep,gt,orig,r['caption']) if rep else {}
    e=mm.get('edit',1);lab='LITTLE' if e<0.1 else ('MEDIUM' if e<0.3 else 'HEAVY')
    fin.append(dict(id=r['id'],caption=r['caption'],n_stable_alts=len(ok),n_alts=len(alts),keep=bool(ok),metrics_orig=r['m_orig'],metrics_rep=mm,edit_label=lab,repair_txt=pick and pick['txt'],judge=r['judge']))
    keep=set(range(len(rep)))-{k for k,b in enumerate(rep) if b in set(orig)}
    ps=[(gt,f"GT {len(gt)} bricks\n"+'\n'.join(textwrap.wrap(r['caption'],46)[:2])),
        (orig,f"model build {len(orig)} | {'STABLE' if go and go['stable'] else 'UNSTABLE'} | score {r['m_orig']['score']}"),
        (rep,f"REPAIR {len(rep)} | {'STABLE' if pick and pick['stable'] else 'UNSTABLE'} ({len(ok)}/{len(alts)} plans stable)\nscore {mm.get('score')} | {lab} edit {e:.0%} | small {mm.get('small')}")]
    for j,(bs,t) in enumerate(ps): draw(fig.add_subplot(len(res),4,i*4+j+1,projection='3d'),bs,t,keep if j==2 else set())
    ax=fig.add_subplot(len(res),4,i*4+4);ax.set_axis_off();ax.text(0,1,'judge: '+'\n'.join(textwrap.wrap(re.sub(r'\s+',' ',r['judge'])[:420],60)),fontsize=6,va='top')
fig.suptitle('Repair v2 (10 training pairs): judge = deepseek-flash vision, plan = deepseek-chat x4 parallel, pick = Gurobi stable then best score. blue = changed bricks, red = floating',fontsize=9)
plt.tight_layout(rect=(0,0,1,0.985));plt.savefig('/mnt/project-files/brickgpt-project/diag_1130/S_v2_compare.png',dpi=90)
json.dump(fin,open(run+'/final.json','w'),indent=1)
for f in fin: print(f['id'],f['keep'],f['n_stable_alts'],f['metrics_orig']['score'],'->',f['metrics_rep'].get('score'),f['edit_label'])
