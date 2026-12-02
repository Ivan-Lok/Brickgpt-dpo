import json,os,ast,sys
sys.path.insert(0,os.path.dirname(__file__))
from lib import parse
D='dl/'
def gens(name):
    out={}
    for f in os.listdir(D+name):
        if f.endswith('.json'):
            d=json.load(open(D+name+'/'+f)); out[d['object_id']]=d
    return out
def devcat():
    dc={}
    for l in open(D+'devcat.jsonl'):
        x=json.loads(l); dc[x['object_id']]=x
    return dc
def dev131():
    d=json.load(open(D+'eval_tablechair.json'));o={}
    for x in d:
        m=x['messages']; m=ast.literal_eval(m) if isinstance(m,str) else m
        o[x['object_id']]=dict(caption=x['caption'],category_id=x['category_id'],gt_bricks=m[-1]['content'])
    return o
