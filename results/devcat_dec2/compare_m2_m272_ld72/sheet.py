import sys,os,textwrap
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lib import parse
from render import cell
def sheet(rows,cols,out,title):
    # rows: list of (label, caption, {col: bricks or None})
    fig=plt.figure(figsize=(2.2*len(cols)+2.2,2.5*len(rows)),dpi=110)
    fig.suptitle(title,fontsize=11,y=0.995)
    n=len(cols)+1
    for r,(lab,cap,d) in enumerate(rows):
        ax=fig.add_subplot(len(rows),n,r*n+1);ax.set_axis_off()
        ax.text(0,.5,lab+'\n'+'\n'.join(textwrap.wrap(cap,34)[:7]),fontsize=6.5,va='center',transform=ax.transAxes)
        for c,col in enumerate(cols):
            ax=fig.add_subplot(len(rows),n,r*n+c+2,projection='3d')
            b=d.get(col)
            if b is None:
                ax.set_axis_off();ax.text2D(.5,.5,'not run yet',ha='center',transform=ax.transAxes,color='gray',fontsize=8);ax.set_title(col,fontsize=7)
            else: cell(parse(b),ax,col)
    plt.tight_layout(rect=(0,0,1,.985))
    fig.savefig(out);plt.close(fig)
