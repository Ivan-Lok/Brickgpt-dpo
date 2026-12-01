exec(open('pick.py').read().split("print('top")[0])
import collections
for m in data:
    H=[h(data[m][o][1]) for o in ids if data[m][o][1]]
    mz=[max(b[4] for b in data[m][o][1]) for o in ids if data[m][o][1]]
    low=[o for o in ids if h(gt[o][1])<=10]
    print(m,'height>=18:',round(sum(x>=18 for x in H)/len(H),3),'maxz dist',collections.Counter(mz).most_common(3),
      'GT-low(<=10) n',len(low),'-> model height>=18:',sum(h(data[m][o][1])>=18 for o in low),'median low h',sorted(h(data[m][o][1]) for o in low)[len(low)//2])
