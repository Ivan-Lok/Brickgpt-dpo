# all chosen x rejected combos (AI-generated, Claude, 2026-12-01)
"""3-level judged best-of-N pairs (AI-generated, Claude, 2026-12-01; Ivan's design 21:26 ET).
  abs3:  DeepSeek grades every STABLE sample F (full match) / R (rough: still the object, misses 1-2 main parts) /
         X (not the object: solid box, blob, broken open frame, scattered). Cache-aware.
  pairs: per prefix, chosen = stable, eos, not runaway/long, level F or R; rejected = lower level stable (G),
         unstable (S, closest small share), or over-long (L). <= max_per_prefix pairs, rejected not reused.
         Global small-share + length balance, caption-hash 80/20 split (same as bon_pairs).
usage: python bon_levels.py abs3 --samples S --pool P --renders R --gt_renders G --cache C --out O
       python bon_levels.py pairs --samples S --scores scores.jsonl --levels O --pool P --out_dir D
"""
import argparse, base64, collections, hashlib, json, os, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bon_judge as bj
from bon_pairs import parse, grid, iou

Q3 = ('Image 1: a human-made reference LEGO model of: "{cap}".\n'
      'Image 2: a generated LEGO model for the same caption.\n'
      'Grade image 2:\n'
      'F = full match: clearly this object AND has all MAIN parts the caption names (e.g. armrests, high back, number '
      'and shape of legs, offset top, base type). Minor details (layers, thickness, slat count, proportions) do not matter.\n'
      'R = rough match: still clearly this kind of object (a recognizable, solid table / chair / stool), but misses one '
      'or two main parts the caption names.\n'
      'X = not a match: not recognizable as the object (solid box, blob, broken open frame, scattered or detached pieces, '
      'runaway tower).\n'
      'Answer on ONE line: "F", or "R: <missing parts>", or "X: <problem>".')
QS = ('Image 1: a human-made reference LEGO model of: "{cap}".\n'
      'Image 2: a generated LEGO model for the same caption.\n'
      'Ignore legs, posts and backrest panels (those are normally solid). Does image 2 contain a SOLID MASS more than '
      'two layers tall: either (a) the tabletop / seat itself is a solid slab thicker than two layers, or (b) an extra '
      'filled block wider than a leg (about 4x4 studs or more) and more than two layers tall, e.g. a solid box under '
      'the top or a solid base block?\n'
      'Answer on ONE line: "Y: <where>" or "N".')
LV = {"F": 2, "R": 1, "X": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["abs3", "pairs", "solid"])
    ap.add_argument("--samples", required=True); ap.add_argument("--pool", required=True)
    ap.add_argument("--renders"); ap.add_argument("--gt_renders"); ap.add_argument("--cache"); ap.add_argument("--out")
    ap.add_argument("--scores"); ap.add_argument("--levels"); ap.add_argument("--out_dir")
    ap.add_argument("--workers", type=int, default=20); ap.add_argument("--max_per_prefix", type=int, default=2)
    ap.add_argument("--min_diff", type=float, default=0.05); ap.add_argument("--fill_slack", type=float, default=0.05)
    ap.add_argument("--solid"); ap.add_argument("--override"); ap.add_argument("--scores_for_solid"); ap.add_argument("--small_tol", type=float, default=0.01); ap.add_argument("--len_ratio_max", type=float, default=1.10)
    a = ap.parse_args()
    pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(a.pool)}
    S = [json.loads(l) for l in open(a.samples)]
    if a.mode == "solid":
        sc = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.scores_for_solid)}
        lv = {json.loads(l)["sample_id"]: json.loads(l)["level"] for l in open(a.levels)}
        cache = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.cache)} if a.cache and os.path.exists(a.cache) else {}
        todo = [r for r in S if r["stable_strict"] and lv.get(r["sample_id"]) in ("F", "R") and r["sample_id"] in sc
                and sc[r["sample_id"]]["fill"] > sc[r["sample_id"]]["gt"]["fill"] + 0.05 and r["sample_id"] not in cache]
        key = os.environ["DEEPSEEK_API_KEY"]
        b64 = lambda b: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}  # noqa: E731

        def one(r):
            p = pool[r["prefix_id"]]
            im, src = bj.img_bytes(r["sample_id"], a.renders, p["prefix_txt"] + r["continuation_txt"])
            g = f"{a.gt_renders}/{r['uid']}.png"
            if os.path.exists(g):
                from PIL import Image; import io
                b = io.BytesIO(); Image.open(g).convert("RGB").resize((256, 256)).save(b, format="PNG"); gb = b.getvalue()
            else:
                gb = bj.voxel_png(p["gt_bricks"])
            ans = bj.deepseek([{"type": "text", "text": QS.format(cap=r["caption"])}, b64(gb), b64(im)], key)
            t = ans.strip().strip('"').upper()
            return dict(sample_id=r["sample_id"], solid=t[0] if t and t[0] in "YN" else "?", raw=ans, img=src)
        with ThreadPoolExecutor(a.workers) as ex:
            new = list(ex.map(one, todo))
        allr = list(cache.values()) + new
        with open(a.out, "w") as f:
            for r in allr: f.write(json.dumps(r) + "\n")
        print(json.dumps(dict(n=len(allr), new=len(new), solid=collections.Counter(r["solid"] for r in allr))))
        return
    if a.mode == "abs3":
        cache = {}
        if a.cache and os.path.exists(a.cache):
            for l in open(a.cache):
                r = json.loads(l)
                if r.get("level") in LV: cache[r["sample_id"]] = r
        todo = [r for r in S if r["stable_strict"] and r["sample_id"] not in cache]
        key = os.environ["DEEPSEEK_API_KEY"]
        b64 = lambda b: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}  # noqa: E731

        def gt(r):
            g = f"{a.gt_renders}/{r['uid']}.png"
            if os.path.exists(g):
                from PIL import Image; import io
                b = io.BytesIO(); Image.open(g).convert("RGB").resize((256, 256)).save(b, format="PNG"); return b.getvalue()
            return bj.voxel_png(pool[r["prefix_id"]]["gt_bricks"])

        def one(r):
            p = pool[r["prefix_id"]]
            im, src = bj.img_bytes(r["sample_id"], a.renders, p["prefix_txt"] + r["continuation_txt"])
            t0 = time.time()
            ans = bj.deepseek([{"type": "text", "text": Q3.format(cap=r["caption"])}, b64(gt(r)), b64(im)], key)
            t = ans.strip().strip('"').upper()
            lev = t[0] if t and t[0] in LV else "?"
            return dict(sample_id=r["sample_id"], prefix_id=r["prefix_id"], uid=r["uid"], img=src, raw=ans, level=lev,
                        why=ans.split(":", 1)[1].strip()[:150] if ":" in ans else "", s=round(time.time() - t0, 2))
        with ThreadPoolExecutor(a.workers) as ex:
            new = list(ex.map(one, todo))
        allr = list(cache.values()) + new
        with open(a.out, "w") as f:
            for r in allr: f.write(json.dumps(r) + "\n")
        print(json.dumps(dict(n=len(allr), new=len(new), levels=collections.Counter(r["level"] for r in allr))))
        return
    sc = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.scores)}
    lv = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.levels)}
    solid = {json.loads(l)["sample_id"]: json.loads(l)["solid"] for l in open(a.solid)} if a.solid else None
    ov = {json.loads(l)["sample_id"]: json.loads(l)["level"] for l in open(a.override)} if a.override and os.path.exists(a.override) else {}
    by = collections.defaultdict(list)
    for r in S:
        if r["sample_id"] in sc:
            x = dict(r, **{k: v for k, v in sc[r["sample_id"]].items() if k in ("runaway", "long", "fill", "small", "gt", "iou")})
            x["level"] = LV.get(lv.get(r["sample_id"], {}).get("level"), None) if r["stable_strict"] else None
            o = ov.get(r["sample_id"])
            if o in ("R", "X") and r["stable_strict"]:
                x["level"] = LV[o]
            if o == "F" and r["stable_strict"]:
                x["level"] = 2
            if o in ("OK", "F") and solid is not None:
                solid[r["sample_id"]] = "N"
            x["why"] = lv.get(r["sample_id"], {}).get("why", "")
            by[r["prefix_id"]].append(x)
    pairs, stats = [], collections.Counter()
    for pid, L in by.items():
        p = pool[pid]; stats["prefixes"] += 1
        full = {}
        for x in L:
            try: full[x["sample_id"]] = parse(p["prefix_txt"] + x["continuation_txt"]) or None
            except Exception: full[x["sample_id"]] = None
        diff = lambda u, v: 1 - iou(full[u["sample_id"]], full[v["sample_id"]]) if full[u["sample_id"]] is not None and full[v["sample_id"]] is not None else 1.0  # noqa: E731
        ok = lambda x: (x["stable_strict"] and x["eos"] and not x["runaway"] and not x["long"] and x["level"] is not None  # noqa: E731
                        and x["level"] >= 1 and (solid.get(x["sample_id"], "N") == "N" if solid is not None else x["fill"] <= x["gt"]["fill"] + a.fill_slack))
        W = sorted([x for x in L if ok(x)], key=lambda x: (x["level"], -abs(x["fill"] - x["gt"]["fill"])), reverse=True)
        if not W: stats["no_chosen"] += 1; continue
        cands = []
        for w in W:
            for l_ in L:
                if l_ is w or diff(w, l_) < a.min_diff: continue
                if l_["stable_strict"] and l_["level"] is not None and l_["level"] < w["level"]:
                    cands.append((0, -(w["level"] - l_["level"]), "G", w, l_))
                elif l_["stable_strict"] is False and not l_["long"]:
                    cands.append((1, abs(l_["small"] - w["small"]), "S", w, l_))
                elif l_["long"] and not (w["level"] < (l_["level"] if l_["level"] is not None else -1)):
                    cands.append((2, -l_["n_bricks"], "L", w, l_))
        cands.sort(key=lambda c: (c[0], c[1]))
        used, kinds = set(), collections.Counter()
        for pr, _, kind, w, l_ in cands:
            if len(used) >= a.max_per_prefix: break
            if (w["sample_id"], l_["sample_id"]) in used: continue
            used.add((w["sample_id"], l_["sample_id"])); stats[f"pairs_{kind}"] += 1
            lname = {2: "F", 1: "R", 0: "X", None: "unstable"}
            pairs.append(dict(
                pair_id=f"bonA{w['j']}{l_['j']}_{kind}_{pid}", uid=p["uid"], variant="prefix", pair_kind=kind,
                level_pair=f"{lname[w['level']]}>{lname[l_['level']] if l_['stable_strict'] else 'unstable'}",
                caption=p["caption"], prefix_txt=p["prefix_txt"], chosen_txt=w["continuation_txt"],
                rejected_txt=l_["continuation_txt"], chosen_eos=w["eos"], rejected_eos=l_["eos"], n_w=w["n_new"],
                n_l=l_["n_new"], prefix_len=p["prefix_len"], stable_l=l_["stable_strict"], small_w=w["small"],
                small_l=l_["small"], fill_w=w["fill"], fill_l=l_["fill"], why_w=w["why"], why_l=l_["why"],
                diff=round(diff(w, l_), 4), chosen_sample=w["sample_id"], rejected_sample=l_["sample_id"], model=w["model"]))
    stats["pairs_pre_balance"] = len(pairs)
    gap = lambda: st.mean(x["small_w"] for x in pairs) - st.mean(x["small_l"] for x in pairs) if pairs else 0  # noqa: E731
    lr = lambda: st.mean(x["n_l"] / max(1, x["n_w"]) for x in pairs if x["pair_kind"] != "L") if any(x["pair_kind"] != "L" for x in pairs) else 1  # noqa: E731
    g0, lr0 = gap(), lr()
    while pairs and (gap() < -a.small_tol or lr() > a.len_ratio_max):
        if gap() < -a.small_tol:
            k = min(range(len(pairs)), key=lambda i: pairs[i]["small_w"] - pairs[i]["small_l"]); stats["drop_small"] += 1
        else:
            k = max((i for i in range(len(pairs)) if pairs[i]["pair_kind"] != "L"), key=lambda i: pairs[i]["n_l"] / max(1, pairs[i]["n_w"])); stats["drop_len"] += 1
        pairs.pop(k)
    held = lambda u: int(hashlib.sha1(u.encode()).hexdigest(), 16) % 1000 < 200  # noqa: E731
    os.makedirs(a.out_dir, exist_ok=True)
    with open(f"{a.out_dir}/train_mix.jsonl", "w") as f, open(f"{a.out_dir}/heldout_guard.jsonl", "w") as h:
        for x in pairs: (h if held(x["uid"]) else f).write(json.dumps(x) + "\n")
    stats.update(pairs=len(pairs), heldout=sum(held(x["uid"]) for x in pairs), small_gap_before=round(g0, 4),
                 small_gap_after=round(gap(), 4), len_ratio_before=round(lr0, 3), len_ratio_after=round(lr(), 3))
    stats["level_pairs"] = collections.Counter(x["level_pair"] for x in pairs)
    json.dump(stats, open(f"{a.out_dir}/summary.json", "w"), indent=1, default=dict); print(json.dumps(stats, default=dict))


if __name__ == "__main__":
    main()
