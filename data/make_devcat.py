"""devcat / fresh_cat / pool_cat (Fable 2 on Ivan 2026-12-02 04:16Z: generalize beyond chair/table). Adapted from data/make_dev2.py
(same exclusions: eval_dataset, all data/*.jsonl + bon/*.jsonl uids/object_ids, fresh_test_200, pool_new_captions; + dev2_130),
near-dup filter (token Jaccard > .8 vs eval + fresh_test_200 + dev2 captions [+ devcat for fresh_cat]), 1 structure + 1 caption/object.
devcat: TEST split, all categories except table/chair, 12 objects/category (all if fewer), seed 20261203.
fresh_cat: TEST split, disjoint from devcat, 10/category, seed 20261204 (sha only; never open/sample).
pool_cat_captions: TRAIN split, non-chair/table, pool_new format, excluding all of the above; shuffled seed 20261205,
interleaved round-robin over categories (uniform sampling by taking a prefix). AI-generated (Claude Controller)."""
import pandas as pd, json, glob, random, re, hashlib, ast, collections
NAMES = {"02691156":"airplane","02747177":"trash_bin","02773838":"bag","02801938":"basket","02808440":"bathtub","02818832":"bed",
 "02828884":"bench","02843684":"birdhouse","02871439":"bookshelf","02876657":"bottle","02880940":"bowl","02924116":"bus",
 "02933112":"cabinet","02942699":"camera","02946921":"can","02954340":"cap","02958343":"car","02992529":"cellphone",
 "03001627":"chair","03046257":"clock","03085013":"keyboard","03207941":"dishwasher","03211117":"display","03261776":"earphone",
 "03325088":"faucet","03337140":"file_cabinet","03467517":"guitar","03513137":"helmet","03593526":"jar","03624134":"knife",
 "03636649":"lamp","03642806":"laptop","03691459":"loudspeaker","03710193":"mailbox","03759954":"microphone","03761084":"microwave",
 "03790512":"motorbike","03797390":"mug","03928116":"piano","03938244":"pillow","03948459":"pistol","03991062":"pot",
 "04004475":"printer","04074963":"remote","04090263":"rifle","04099429":"rocket","04225987":"skateboard","04256520":"sofa",
 "04330267":"stove","04379243":"table","04401088":"telephone","04460130":"tower","04468005":"train","04530566":"vessel","04554684":"washer"}
TC = {"04379243", "03001627"}
D = "/home/ubuntu/hf_cache/hub/datasets--AvaLovelace--StableText2Brick/snapshots/*/data/"
cols = ["structure_id", "object_id", "category_id", "captions", "bricks"]
te = pd.read_parquet(glob.glob(D + "test-*.parquet")[0], columns=cols)
tr = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(D + "train-*.parquet"))])
ev = json.load(open("data/eval_dataset.json"))
used = {e["object_id"] for e in ev}
for f in glob.glob("data/*.jsonl") + glob.glob("bon/*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        for k in ("uid", "object_id"):
            if isinstance(r.get(k), str): used.add(r[k])
fresh = [json.loads(l) for l in open("data/fresh_test_200.jsonl")]; dev2 = [json.loads(l) for l in open("data/dev2_130.jsonl")]
tok = lambda s: set(re.findall(r"[a-z]+", s.lower()))
ref = [tok(e["caption"]) for e in ev] + [tok(r["caption"]) for r in fresh] + [tok(r["caption"]) for r in dev2]
def neardup(c, extra=()):
    a = tok(c); return any(len(a & b) / max(1, len(a | b)) > .8 for b in list(ref) + list(extra))
def pick(df, per, seed, exclude, extra_ref=()):
    rng = random.Random(seed); by = {}
    for r in df.itertuples():
        if r.category_id in TC or r.object_id in exclude: continue
        by.setdefault(r.object_id, []).append(r)
    out = []; st = collections.Counter()
    for cat in sorted({rs[0].category_id for rs in by.values()}):
        objs = sorted(o for o, rs in by.items() if rs[0].category_id == cat); rng.shuffle(objs); k = 0
        for o in objs:
            if per is not None and k >= per: break
            r = rng.choice(by[o]); c = rng.choice(list(r.captions))
            if neardup(c, extra_ref): st["neardup"] += 1; continue
            lines = [l for l in r.bricks.splitlines() if l.strip()]
            out.append(dict(object_id=o, category_id=cat, category_name=NAMES.get(cat, cat), structure_id=r.structure_id, caption=c,
                            gt_bricks=r.bricks, gt_n=len(lines), gt_height=max(int(l.split(",")[-1].rstrip(")")) for l in lines) + 1)); k += 1
    return out, st
def write(out, name):
    txt = "".join(json.dumps(x, sort_keys=True) + "\n" for x in out); open(f"data/{name}.jsonl", "w").write(txt)
    h = hashlib.sha256(txt.encode()).hexdigest(); open(f"data/{name}.sha256", "w").write(h + f"  {name}.jsonl\n"); return h
excl = used | {r["object_id"] for r in fresh} | {r["object_id"] for r in dev2}
devcat, s1 = pick(te, 12, 20261203, excl); hd = write(devcat, "devcat")
fc, s2 = pick(te, 10, 20261204, excl | {x["object_id"] for x in devcat}, [tok(x["caption"]) for x in devcat]); hf = write(fc, "fresh_cat")
P = ev[0]["messages"]; P = ast.literal_eval(P) if isinstance(P, str) else P
sysm = P[0]["content"]; um = P[1]["content"]; pre = um[: um.index("### Input:\n") + len("### Input:\n")]
json.dump([dict(design_name=f"devcat_{i}", category_id=x["category_id"], object_id=x["object_id"], caption=x["caption"], is_stable=True,
                messages=[dict(role="system", content=sysm), dict(role="user", content=pre + x["caption"]), dict(role="assistant", content=x["gt_bricks"])])
           for i, x in enumerate(devcat)], open("data/devcat_eval.json", "w"))
ex3 = excl | {x["object_id"] for x in devcat} | {x["object_id"] for x in fc}
pc, s3 = pick(tr, None, 20261205, ex3)
bycat = collections.defaultdict(list)
for x in pc: bycat[x["category_id"]].append(x)
rng = random.Random(20261205); [rng.shuffle(v) for v in bycat.values()]
inter = []; i = 0
while any(bycat.values()):
    for c in sorted(bycat):
        if bycat[c]: inter.append(bycat[c].pop())
pool = [dict(prefix_id="c" + hashlib.md5(x["object_id"].encode()).hexdigest()[:11], uid=x["object_id"], category=x["category_id"],
             category_name=x["category_name"], caption=x["caption"], gt_bricks=x["gt_bricks"], gt_n=x["gt_n"], gt_height=x["gt_height"],
             prefix_txt="", prefix_len=0, src="train_cat", order=j) for j, x in enumerate(inter)]
hp = write(pool, "pool_cat_captions")
cnt = lambda L, k: dict(sorted(collections.Counter(x[k] for x in L).items()))
rep = dict(devcat_sha=hd, fresh_cat_sha=hf, pool_cat_sha=hp, n=dict(devcat=len(devcat), fresh_cat=len(fc), pool_cat=len(pool)),
           neardup=dict(devcat=s1["neardup"], fresh_cat=s2["neardup"], pool=s3["neardup"]),
           per_cat={c: dict(name=NAMES.get(c, "?"), test_objects=int(te[te.category_id == c].object_id.nunique()),
                            train_objects=int(tr[tr.category_id == c].object_id.nunique()),
                            devcat=cnt(devcat, "category_id").get(c, 0), fresh_cat=cnt(fc, "category_id").get(c, 0),
                            pool_cat=cnt(pool, "category").get(c, 0)) for c in sorted(set(te.category_id) | set(tr.category_id))})
json.dump(rep, open("data/devcat_report.json", "w"), indent=1); print(json.dumps(rep))
