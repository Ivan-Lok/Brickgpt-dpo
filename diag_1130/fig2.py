import numpy as np
from PIL import Image, ImageDraw, ImageFont
exec(open('fig.py').read().split("ms=[")[0].split("import json,matplotlib")[0])
R='/tmp/claude-0/r/'
src=open('fig.py').read(); exec(src[src.index('ex=['):src.index('ms=[')])
ms=[('gt','GT'),('sft','SFT'),('prefix','DPO ep2'),('prefix_ep4','DPO ep4')]
def crop(p):
    im=Image.open(p).convert('RGB'); a=np.asarray(im).astype(int); bg=a[2,2]
    ys,xs=np.where(np.abs(a-bg).sum(2)>40); pad=20
    im=im.crop((max(0,xs.min()-pad),max(0,ys.min()-pad),min(a.shape[1],xs.max()+pad),min(a.shape[0],ys.max()+pad)))
    s=max(im.size); c=Image.new('RGB',(s,s),tuple(bg)); c.paste(im,((s-im.size[0])//2,(s-im.size[1])//2)); return c.resize((300,300))
import glob
fp=[f for f in glob.glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'DejaVuSans.ttf' in f or 'Bold' not in f]
F=lambda n: ImageFont.truetype(fp[0],n) if fp else ImageFont.load_default()
T=300;G=10;CAP=40;HEAD=50;LW=40
W=LW+4*(T+G); H=HEAD+len(ex)*(T+CAP+G)
out=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(out)
for j,(m,mn) in enumerate(ms): d.text((LW+j*(T+G)+T//2-40,12),mn,fill='black',font=F(26))
for i,(o,tag,t) in enumerate(ex):
    y=HEAD+i*(T+CAP+G)
    for j,(m,_) in enumerate(ms): out.paste(crop(R+f'{m}_{o}.png'),(LW+j*(T+G),y))
    d.text((LW,y+T+6),tag+'  |  '+t,fill='black',font=F(20))
out.save('/mnt/project-files/examples_1130/odd_patterns_examples.png')
print(fp[:1])
