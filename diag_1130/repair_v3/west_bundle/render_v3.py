"""usage: python3 render_v3.py <run dir> -> diag_1130/S_v3_compare.png + <run>/final.json (AI-generated 2026-11-30)"""
import os,json,sys,re,textwrap
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from v2 import *
run=sys.argv[1];D=json.load(open(run+'/res.json'));G=json.load(open(run+'/gurobi.json')) if os.path.exists(run+'/gurobi.json') else {}
def draw(ax,bs,title,hl=set()):
    ax.set_axis_off();ax.set_title(title,fontsize=7)
    if not bs: return
    g={i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z=max(b[4] for b in bs)+1;S=max(20,Z);vox=np.zeros((20,20,S),bool);col=np.empty((20,20,S),object)
    for k,(h,w,x,y,z) in enumerate(bs):
        vox[x:x+h,y:y+w,z]=True;col[x:x+h,y:y+w,z]=('#1f6fe0' if k in hl else pal[k%5]) if k in g else '#e0453a'
    ax.voxels(vox,facecolors=col,edgecolor='#444',linewidth=0.12);ax.set_box_aspect((1,1,S/20));ax.view_init(22,-55)
res=D['results'];fin=[];fig=plt.figure(figsize=(14,3.1*len(res)+0.8))
for i,r in enumerate(res):
    gt=P(r['gt_txt']);orig=P(r['orig_txt']);so=sum(h*w<=2 for h,w,*_ in orig)/len(orig)
    go=G.get(f"{i}_0",G.get(f"{i}_o",{})).get('rejected')
    cand=[]
    for li,l in enumerate(r['loops']):
        if not l['txt']: continue
        bs=P(l['txt']);g=G.get(f"{i}_{li}",{}).get('repair') or ({'stable':l.get('stable')} if l.get('stable') is not None else None);m=metrics(bs,gt,orig,r['caption'])
        sm_ok=abs(m['small']-so)<=0.10
        cand.append(dict(li=li,bs=bs,ok=l['ok'],stable=(None if not g or g.get('stable') is None else bool(g['stable'])),sm_ok=sm_ok,m=m,rounds=len(l['rounds']),gti=l['gt_ignored'],gtr=l['gt_reason'],blind=l['blind']))
    passing=[c for c in cand if c['ok'] and c['stable'] is True and c['sm_ok']]
    pick=max(passing,key=lambda c:c['m']['score']) if passing else (max(cand,key=lambda c:(c['ok'],bool(c['stable']),c['m']['score'])) if cand else None)
    fin.append(dict(uid=r['uid'],caption=r['caption'],kept=bool(passing),n_loops_ok=sum(l['ok'] for l in r['loops']),n_pass=len(passing),
        gt_ignored_loops=sum(l['gt_ignored'] for l in r['loops']),rounds=[len(l['rounds']) for l in r['loops']],pick=pick and {k:v for k,v in pick.items() if k!='bs'},repair_txt=pick and TXT(pick['bs'])))
    ps=[(gt,f"GT {len(gt)} bricks\n"+'\n'.join(textwrap.wrap(r['caption'],48)[:2])),(orig,f"model build {len(orig)} | {'STABLE' if go and go['stable'] else 'UNSTABLE'}")]
    if pick:
        st='KEEP' if passing else 'DROP'
        ps.append((pick['bs'],f"REPAIR [{st}] {len(pick['bs'])} | {'not checked' if pick['stable'] is None and not passing else ('STABLE' if pick['stable'] else 'UNSTABLE')} | vision {'match' if pick['ok'] else 'no match'}\nedit {pick['m']['edit']:.0%} | small {pick['m']['small']:.2f} (orig {so:.2f}) | rounds {pick['rounds']}"))
    else: ps.append(([],"no valid plan (all 4 loops: floating or edit>30%)"))
    origset=set(orig)
    for j,(bs,t) in enumerate(ps): draw(fig.add_subplot(len(res),4,i*4+j+1,projection='3d'),bs,t,{k for k,b in enumerate(bs) if b not in origset} if j==2 else set())
    ax=fig.add_subplot(len(res),4,i*4+4);ax.set_axis_off()
    txt=f"passed loops {len(passing)}/4 | vision-ok loops {fin[-1]['n_loops_ok']}/4 | GT ignored in {fin[-1]['gt_ignored_loops']}/4\n"
    if pick: txt+="blind: "+re.sub(r'\s+',' ',pick['blind'] or '-')[:200]+"\n"+("GT ignored: "+(pick['gtr'] or '')[:160] if pick['gti'] else '')
    ax.text(0,1,'\n'.join(textwrap.fill(s,62) for s in txt.split('\n')),fontsize=6,va='top')
fig.suptitle('Repair v3 closed loop (10 unpaired training captions, harvest_tc): plan deepseek-chat x4 loops, render -> blind + check (deepseek-flash vision), max 3 rounds; filter = vision match + Gurobi + edit<=50% above prefix + small share +-10pp. blue = changed bricks',fontsize=8)
plt.tight_layout(rect=(0,0,1,0.985));plt.savefig(run+'/S_v3_compare.png',dpi=85)
json.dump(fin,open(run+'/final.json','w'),indent=1)
for f in fin: print(f['uid'][:8],f['kept'],f['n_pass'],f['n_loops_ok'],f['gt_ignored_loops'],f['rounds'])
