#!/usr/bin/env python3
"""Build FVB-phys / stab-h2 DPO train+held-out sets (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md). 0 GPU.
Usage: python3 -I build_train.py --cutoff <tag> [--exclude_scan] [--out <dir>] [--near_end 0.85]
Spec: STATE.md 'Train spec'. near-end = cut_frac (prefix_len / n_source_bricks) >= --near_end (default .90; my definition, not in spec).
Needs: pip tokenizers (+ notes/fvb_full/tokenizer/tokenizer.json = base model tokenizer); falls back to regex proxy."""
import argparse, json, glob, os, random, hashlib, collections, re
import numpy as np
B = "/mnt/project-files/brickgpt-project/"; F = B + "notes/fvb_full/"
ap = argparse.ArgumentParser(); ap.add_argument("--cutoff", required=True); ap.add_argument("--exclude_scan", action="store_true"); ap.add_argument("--out"); ap.add_argument("--near_end", type=float, default=.90); ap.add_argument("--seed", type=int, default=20261201)
a = ap.parse_args(); OUT = a.out or F + f"train_{a.cutoff}/"; os.makedirs(OUT, exist_ok=True)
try:
    from tokenizers import Tokenizer
    _t = Tokenizer.from_file(F + "tokenizer/tokenizer.json"); ntok = lambda s: len(_t.encode(s, add_special_tokens=False).ids); TOK = "real(tokenizers, base tokenizer.json)"
except Exception: ntok = lambda s: len(re.findall(r"\d+|[A-Za-z]+|[(),\n]", s)); TOK = "regex proxy"
def load(fn): return [json.loads(l) for l in open(F + fn)] if os.path.exists(F + fn) else []
# pool info for near-end
POOL = {}
for f in glob.glob(B + "notes/shape_cut/fvb_pilot2_*_clean.jsonl") + glob.glob(B + "notes/shape_cut/fvb_full_b*_*.jsonl") + glob.glob(B + "notes/shape_cut/fvb_scan_b*_*.jsonl"):
    for l in open(f):
        try: p = json.loads(l)
        except Exception: continue
        if isinstance(p, dict) and "n_source_bricks" in p:
            cid = p.get("cut_id") or (f"{p['source_prefix_id']}:{p['source_sample']}:scan" if p.get("cut_method") == "scan" else None)
            if cid: POOL[cid] = p
def prep(rows):
    out = []
    for r in rows:
        r = dict(r); p = POOL.get(r["cut_id"]); r["cut_frac"] = (r["prefix_len"] / p["n_source_bricks"]) if p else None
        r["near_end"] = bool(r["cut_frac"] is not None and r["cut_frac"] >= a.near_end); r["near_scratch"] = bool(r.get("near_scratch"))
        r["cut_method"] = r.get("cut_method", "flagged"); r["tok_w"] = ntok(r["chosen_txt"]); r["tok_l"] = ntok(r["rejected_txt"]); r["d_tok_rel"] = abs(r["tok_w"] - r["tok_l"]) / max(1, (r["tok_w"] + r["tok_l"]) / 2)
        out.append(r)
    return out
fvb = prep(load("fvb_phys_pairs.jsonl")); stab = prep(load("stab_h2_pairs_all.jsonl"))
if a.exclude_scan: fvb = [r for r in fvb if r.get("cut_method") != "scan"]; stab = [r for r in stab if r.get("cut_method") != "scan"]   # scan pairs are merged in the cumulative files (default included)
cat = lambda r: "table" if r["category"].endswith("243") else "chair"
# ---- caption split (union of captions; stratified by category; same split both arms)
cap_cat = {}
for r in fvb + stab: cap_cat[r["caption"]] = cat(r)
def is_held(caption):   # deterministic, grows-safe: sha256(normalised caption + "20261201") mod 100 < 20
    norm = re.sub(r"\s+", " ", caption.strip().lower())
    return int(hashlib.sha256((norm + "20261201").encode()).hexdigest(), 16) % 100 < 20
held = {c for c in cap_cat if is_held(c)}; SPLIT = "hash<20 (fixed 20%, no fallback)"
# ---- caps
def cap(rows, seed):
    rng = random.Random(seed); log = {}
    rows = sorted(rows, key=lambda r: r["pair_id"]); by = collections.defaultdict(list)
    for r in rows: by[r["caption"]].append(r)
    kept = []
    for c, v in sorted(by.items()):
        rng.shuffle(v); kept += v[:4]
    log["per_caption_cap4_dropped"] = len(rows) - len(kept)
    for flag, nm in (("near_scratch", "near_scratch"), ("near_end", "near_end")):
        for _ in range(2):   # near_scratch cap then near_end cap (re-check once more)
            n_f = [r for r in kept if r[flag]]; rest = [r for r in kept if not r[flag]]
            mx = int(0.15 / 0.85 * len(rest))
            if len(n_f) > mx:
                rng.shuffle(n_f); log[nm + "_dropped"] = log.get(nm + "_dropped", 0) + len(n_f) - mx; kept = rest + n_f[:mx]
    return sorted(kept, key=lambda r: r["pair_id"]), log
fvb_tr_all = [r for r in fvb if r["caption"] not in held]; fvb_ho = [r for r in fvb if r["caption"] in held]
stab_tr_all = [r for r in stab if r["caption"] not in held]; stab_ho = [r for r in stab if r["caption"] in held]
fvb_tr, log_f = cap(fvb_tr_all, a.seed); stab_full_tr, log_s = cap(stab_tr_all, a.seed + 1)
# ---- stab-h2 matched subsample: exactly |FVB train| pairs, same chair/table counts
rng = random.Random(a.seed + 2); need = collections.Counter(cat(r) for r in fvb_tr); stab_tr = []; warn = []
tot = sum(need.values()); lim = {"near_scratch": int(0.15 * tot), "near_end": int(0.15 * tot)}; cnt = collections.Counter()
pool_all = list(stab_full_tr); rng.shuffle(pool_all); got = collections.Counter()
for r in pool_all:   # greedy: category quotas = FVB's, near-scratch / near-end <=15% of final
    c = cat(r)
    if got[c] >= need[c]: continue
    if any(r[f] and cnt[f] >= lim[f] for f in lim): continue
    stab_tr.append(r); got[c] += 1
    for f in lim: cnt[f] += bool(r[f])
for c in need:
    if got[c] < need[c]: warn.append(f"stab-h2 only {got[c]} {c} train pairs < FVB {need[c]}")
stab_tr = sorted(stab_tr, key=lambda r: r["pair_id"])
def lm(rows):
    for thr in (.05, .10):
        s = [r for r in rows if r["d_tok_rel"] <= thr]
        if len(s) >= 40 or thr == .10: return s, thr
def w(fn, rows):
    open(OUT + fn, "w").write("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")); return fn
files = {"fvb_train": w("fvb_train.jsonl", fvb_tr), "stab_h2_train": w("stab_h2_train.jsonl", stab_tr), "stab_h2_full_train_reportonly": w("stab_h2_full_train.jsonl", stab_full_tr)}
S = {"cutoff": a.cutoff, "include_scan": not a.exclude_scan, "tokenizer": TOK, "seed": a.seed, "split_heldout_frac": SPLIT, "near_end_def": f"cut_frac>={a.near_end}", "warnings": warn}
def stats(rows):
    n = max(1, len(rows)); return dict(pairs=len(rows), captions=len({r["caption"] for r in rows}), chair=sum(cat(r) == "chair" for r in rows), table=sum(cat(r) == "table" for r in rows), near_scratch_share=round(sum(r["near_scratch"] for r in rows) / n, 3), near_end_share=round(sum(r["near_end"] for r in rows) / n, 3), scan_share=round(sum(r["cut_method"] == "scan" for r in rows) / n, 3), max_pairs_per_caption=max(collections.Counter(r["caption"] for r in rows).values()) if rows else 0)
def probe(rows):
    from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold
    if len(rows) < 6: return "n<6"
    g = np.array([hash(r["caption"]) % 10**6 for r in rows]); res = {}
    for fn, f in {"d_tokens": lambda r: r["tok_w"] - r["tok_l"], "d_bricks": lambda r: r["n_full_w"] - r["n_full_l"], "d_height": lambda r: r["H_w"] - r["H_l"]}.items():
        d = np.array([f(r) for r in rows], float); sd = d.std() or 1
        X = np.concatenate([d, -d])[:, None] / sd; y = np.concatenate([np.ones(len(d)), np.zeros(len(d))]); gg = np.concatenate([g, g]); acc = []
        for tr, te in GroupKFold(min(5, len(set(g)))).split(X, y, gg): acc.append((LogisticRegression(fit_intercept=False).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
        res[fn] = round(float(np.mean(acc)), 2)
    return res
S["heldout_captions"] = len(held); S["heldout_share_by_category"] = {c: f"{sum(1 for k,v in cap_cat.items() if v==c and k in held)}/{sum(1 for v in cap_cat.values() if v==c)}" for c in ("chair","table")}; S["train_captions_total"] = len(cap_cat) - len(held)
S["arms"] = {}
for nm, tr, ho, lg in (("fvb", fvb_tr, fvb_ho, log_f), ("stab_h2", stab_tr, stab_ho, {})):
    sub, thr = lm(ho); w(f"{nm}_heldout.jsonl", ho); w(f"{nm}_heldout_lenmatched.jsonl", sub)
    files[nm + "_heldout"] = f"{nm}_heldout.jsonl"; files[nm + "_heldout_lenmatched"] = f"{nm}_heldout_lenmatched.jsonl"
    S["arms"][nm] = dict(train=stats(tr), train_probe=probe(tr), heldout_probe=probe(ho), heldout_probe_lenmatched=probe(sub), caps_applied=lg, heldout=stats(ho), heldout_lenmatched=dict(threshold=thr, **stats(sub)),
        heldout_by_tags=dict(category=dict(collections.Counter(cat(r) for r in ho)), cut_method=dict(collections.Counter(r["cut_method"] for r in ho)), near_scratch=sum(r["near_scratch"] for r in ho)))
S["arms"]["stab_h2_full_reportonly"] = dict(train=stats(stab_full_tr), caps_applied=log_s, train_probe=probe(stab_full_tr))
S["pre_cap_train_pairs"] = dict(fvb=len(fvb_tr_all), stab_h2=len(stab_tr_all)); S["total_pairs"] = dict(fvb=len(fvb), stab_h2=len(stab))
S["sha256"] = {fn: hashlib.sha256(open(OUT + fn, "rb").read()).hexdigest()[:16] for fn in os.listdir(OUT) if fn.endswith(".jsonl")}
json.dump(S, open(OUT + "summary.json", "w"), indent=1); print(json.dumps(S, indent=1))
