# Showcase: SFT unstable -> ep2 AND ep4 stable, not dense, DSG high, size close to GT, highest voxel IoU with GT. AI-generated (Claude) 2026-12-01.
import sys; sys.argv=['x','/tmp/claude-0/gal/out/']
exec(open('/tmp/claude-0/gal/gallery.py').read().split('rng = random.Random(0)')[0])
def iou(a,i):
    A=grid(B[a][i]); G=grid(B['gt'][i]); Z=max(A.shape[2],G.shape[2])
    A=np.pad(A,((0,0),(0,0),(0,Z-A.shape[2]))); G=np.pad(G,((0,0),(0,0),(0,Z-G.shape[2]))); return (A&G).sum()/max(1,(A|G).sum())
cand=[]
for i in ids:
    if st('sft',i)[0]: continue
    ok=all(st(a,i)[0] and not dense(a,i) and 0.7<=F[a][i]['n']/F['gt'][i]['n']<=1.4 and DS[a].get(i,0)>=.75 for a in ('ep2','ep4'))
    if ok: cand.append((iou('ep2',i)+iou('ep4',i),i))
cand.sort(reverse=True); print('candidates',len(cand))
ch=[i for s,i in cand if CAT[i]=='chair'][:5]; tb=[i for s,i in cand if CAT[i]=='table'][:5]
print(len(ch),len(tb))
sel=ch[:4]+tb[:4]; rest=sel[4:] if False else None
cmp_sheet([(i,'') for i in ch[:4]],'S1_showcase_chairs.jpg','Showcase: SFT falls over, prefix-DPO builds the described chair and it stands',['gt','sft','ep2','ep4'])
cmp_sheet([(i,'') for i in tb[:4]],'S2_showcase_tables.jpg','Showcase: SFT falls over, prefix-DPO builds the described table and it stands',['gt','sft','ep2','ep4'])
json.dump({'chairs':ch[:4],'tables':tb[:4],'n_candidates':len(cand)},open(OUT+'showcase_index.json','w'))
