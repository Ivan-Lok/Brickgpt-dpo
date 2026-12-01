import json,sys,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R='/mnt/project-files/brickgpt-project/';OUT=sys.argv[1]
g=json.load(open(R+'notes/fvb_full/dev131_fvb_it1_e2/densguard_summary.json'))
def q(path,arm):
    L=[j for j in map(json.loads,open(path)) if j['arm']==arm and j.get('seed',0)==0]
    return np.mean([j['score'] for j in L]),np.mean([j['passed'].get('Q1',False) for j in L])
ds={'ep2':q(R+'dsg/results/full_both_s0.jsonl','prefix'),'ep4':q(R+'dsg/results/full_both_s0.jsonl','prefix_ep4'),'fvb_it1_e2':q(R+'dsg/results/fvb_it1_e2_both_s0.jsonl','fvb_it1_e2')}
gm={'ep2':q(R+'dsg/results/gemini/full_both_medium_s0.jsonl','prefix'),'ep4':q(R+'dsg/results/gemini/full_both_medium_s0.jsonl','prefix_ep4'),'fvb_it1_e2':q(R+'dsg/results/gemini/fvb_it1_e2_both_medium_s0.jsonl','fvb_it1_e2')}
rows=[];hdr=['dev131 (n=131)','ep2','ep4','FVB (it1 e2)']
def r(name,f): rows.append([name]+[f(a) for a in ['ep2','ep4','fvb_it1_e2']])
A=lambda a:g[a]['all']
r('Stable@1 tol0',lambda a:f"{A(a)['a_stable@0']:.3f}")
r('Stable@1 tol1e-6',lambda a:f"{A(a)['a_stable@1e-06']:.3f}")
r('fill (GT .320)',lambda a:f"{A(a)['fill']:.3f}")
r('dense rate (fill>GT+.1)',lambda a:f"{A(a)['dense_rate']:.2f}")
r('stable AND not dense @0',lambda a:f"{A(a)['b_stable_and_not_dense@0']:.3f}")
r('stable AND not dense @1e-6',lambda a:f"{A(a)['b_stable_and_not_dense@1e-06']:.3f}")
r('DSG DeepSeek',lambda a:f"{ds[a][0]:.3f}")
r('DSG Gemini',lambda a:f"{gm[a][0]:.3f}")
r('Q1 (is it a chair/table?) DS',lambda a:f"{ds[a][1]:.3f}")
r('Q1 Gemini',lambda a:f"{gm[a][1]:.3f}")
print(json.dumps(rows,indent=0))
# training
def ep(path,key='FVB_phys'):
    return json.load(open(path))[key]['epochs']
t1=ep(R+'notes/fvb_full/train_it1_1418/results/it1_summary.json');t2=ep(R+'notes/fvb_full/train_it1_1418/results_it2/it2_summary.json')
trows=[]
for name,E in [('it1 lr2e-4',t1),('it2 lr5e-5',t2)]:
    seen=set()
    for e in E:
      if e["epoch"] in seen: continue
      seen.add(e["epoch"]); trows.append([name,str(e['epoch']),str(e['step']),f"{e['train_loss']:.3f}",f"{e['eval_loss']:.3f}",f"{e['eval_acc']:.3f}",f"{e['mean_dlogp_chosen_per_token']:+.4f}",f"{e['frac_chosen_up']:.2f}"])
th=['run','epoch','step','train loss','held-out loss','held-out acc','Δlogp chosen/tok','frac chosen↑']
fig,ax=plt.subplots(2,1,figsize=(9,3.2+0.28*len(trows)),gridspec_kw={'height_ratios':[len(rows)+1,len(trows)+1]})
for a,(h,rw,t) in zip(ax,[(hdr,rows,'FVB vs ep2 vs ep4 on dev131 (same 131 captions, seed 0)'),(th,trows,'FVB training (190 train / 50 held-out pairs, from ep2). Evaluated model = it1 epoch 2 (step 24)')]):
    a.axis('off');a.set_title(t,fontsize=10,weight='bold',loc='left')
    tb=a.table(cellText=rw,colLabels=h,loc='upper center',cellLoc='center');tb.auto_set_font_size(False);tb.set_fontsize(8.5);tb.scale(1,1.25)
    for (i,j),c in tb.get_celld().items():
        if i==0:c.set_facecolor('#e8eaed');c.set_text_props(weight='bold')
        if h is th and i>0 and rw[i-1][0]=='it1 lr2e-4' and rw[i-1][1]=='2':c.set_facecolor('#fff3c4')
plt.tight_layout();plt.savefig(OUT+'0_summary_tables.png',dpi=130);print('ok')
