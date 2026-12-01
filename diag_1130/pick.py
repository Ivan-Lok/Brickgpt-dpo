exec(open('an2.py').read().split("print('--- long")[0].replace("print(","(lambda *a,**k:None)("))
def h(bs): return len({b[4] for b in bs})
rows=[]
for o in ids:
    g=gt[o][1]; s=data['sft'][o][1]; e=data['ep4'][o][1]
    one=lambda bs: sum(b[0]*b[1]==1 for b in bs)/len(bs)
    rows.append((o,gt[o][0][:50],len(g),len(s),len(e),run(s),run(e),round(one(g),2),round(one(s),2),round(one(e),2),h(g),h(e),data['ep4'][o][2]))
print('top ep4 run vs sft'); [print(r) for r in sorted(rows,key=lambda r:r[5]-r[6])[:5]]
print('1x1 loss'); [print(r) for r in sorted(rows,key=lambda r:-(r[7]-r[9]))[:5]]
print('tall'); [print(r) for r in sorted(rows,key=lambda r:-r[11]/r[10])[:5]]
