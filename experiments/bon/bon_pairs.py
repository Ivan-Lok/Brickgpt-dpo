"""Re-rank best-of-N samples into DPO prefix pairs [v2: CLIP/DINO pair types, Ivan 2026-11-30] (AI-generated, Claude, 2026-11-30; see AI_USE_LOG.md). CPU only.

Per sample (full build = prefix + continuation) vs the caption's GT build:
  feasible  = Gurobi stable at tol 0 (eval label) AND eos AND n_bricks <= 1.5*GT AND height <= GT height + 3
  iou       = voxel IoU vs GT (caption-fidelity proxy; CLIP can be added later with --clip)
  fill_err  = |fill - fill_GT|, fill = occupied cells / bbox volume (penalises solid boxes AND sparse blobs)
  holes     = empty cells in the bbox of the biggest layer (seat / table top), excess over GT's
  Q = iou - W_FILL*fill_err - W_HOLE*max(0, holes - holes_GT)
Pairs per prefix (at most --max_per_prefix):
  S (stability): chosen = feasible with best Q; rejected = an UNSTABLE sample (tol 0), the one whose small-brick
                 share is closest to the chosen's (so "fewer 1x1" is not what separates chosen from rejected).
  Q (quality):   chosen = best feasible; rejected = a stable sample that is runaway / not eos / has Q lower by
                 >= --q_margin.
Balance: afterwards, if mean small share(chosen) < mean small share(rejected) - --small_tol, drop the pairs with the
most negative delta until it is within tolerance (fixes the 1x1 = bad shortcut, odd_patterns C).
Every sample's scores go to <out_dir>/scores.jsonl; every pair keeps both sample_ids and their scores.
Output train_mix.jsonl has the same fields as runs/final/data/train_prefix.jsonl.
"""
import argparse
import json
import re
import statistics as st
from collections import Counter, defaultdict

import numpy as np

PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
W_FILL, W_HOLE = 1.0, 0.5


def parse(t):
    return [tuple(map(int, m.groups())) for m in PAT.finditer(t or "")]


def grid(bs, Z=None):
    Z = Z or (max(b[4] for b in bs) + 1)
    g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs:
        if z < Z:
            g[x:x + h, y:y + w, z] = True
    return g


def feats(bs):
    if not bs:
        return None
    g = grid(bs)
    xs, ys, zs = np.where(g)
    vol = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) * (np.ptp(zs) + 1)
    area = g.sum((0, 1))
    top = g[:, :, int(np.argmax(area))]
    tx, ty = np.where(top)
    holes = 1 - top.sum() / ((np.ptp(tx) + 1) * (np.ptp(ty) + 1))
    dl = [(g[:, :, z] ^ g[:, :, z + 1]).sum() / max(1, (g[:, :, z] | g[:, :, z + 1]).sum()) for z in range(g.shape[2] - 1)]
    return dict(n=len(bs), height=g.shape[2], dlayer=float(np.mean(dl)) if dl else 0.0, fill=float(g.sum() / vol), holes=float(holes),
                small=sum(h * w <= 2 for h, w, *_ in bs) / len(bs), one=sum(h * w == 1 for h, w, *_ in bs) / len(bs))


def iou(a, b):
    Z = max(max(x[4] for x in a), max(x[4] for x in b)) + 1
    ga, gb = grid(a, Z), grid(b, Z)
    return float((ga & gb).sum() / max(1, (ga | gb).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--clip", nargs="*", default=[], help="clip.jsonl files (sample_id, clip, dino_vs_gt, clip_img_vs_gt)")
    ap.add_argument("--gt_clip", nargs="*", default=[], help="gt_clip.jsonl files (uid, clip)")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--types", default="S,C,F,L", help="pair types to emit, priority order (S,C,L,Q)")
    ap.add_argument("--max_per_prefix", type=int, default=2)
    ap.add_argument("--clip_margin", type=float, default=0.015)
    ap.add_argument("--gt_clip_slack", type=float, default=None, help="optional: chosen CLIP >= own GT CLIP - slack")
    ap.add_argument("--abs_clip_floor", type=float, default=0.3068, help="fixed floor = GT p10 on the 131 eval")
    ap.add_argument("--fill_slack", type=float, default=0.05, help="chosen fill <= GT fill + slack (no solid boxes)")
    ap.add_argument("--f_holes", type=float, default=0.05, help="type F: rejected top-hole fraction >= chosen + this")
    ap.add_argument("--f_dlayer", type=float, default=0.10, help="type F: or layer-to-layer change >= chosen + this")
    ap.add_argument("--f_clip_band", type=float, default=0.01, help="type F: |CLIP diff| <= band")
    ap.add_argument("--q_margin", type=float, default=0.05)
    ap.add_argument("--min_diff", type=float, default=0.05, help="min voxel symmetric difference (1-IoU) chosen vs rejected")
    ap.add_argument("--small_tol", type=float, default=0.01)
    ap.add_argument("--len_ratio_max", type=float, default=1.10, help="cap mean n_l/n_w over non-L pairs")
    ap.add_argument("--heldout_frac", type=float, default=0.2, help="caption-level held-out split -> heldout_guard.jsonl")
    ap.add_argument("--max_ratio", type=float, default=1.5)
    ap.add_argument("--long_ratio", type=float, default=2.0)
    ap.add_argument("--max_dh", type=int, default=3)
    args = ap.parse_args()
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    types = args.types.split(",")

    pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(args.pool)}
    CL = {}
    for f in args.clip:
        for l in open(f):
            r = json.loads(l); CL[r["sample_id"]] = r
    GC = {}
    for f in args.gt_clip:
        for l in open(f):
            r = json.loads(l); GC[r["uid"]] = r["clip"]
    use_clip = bool(CL)
    by = defaultdict(list)
    seen = set()
    for f in args.samples:
        for l in open(f):
            try:
                s = json.loads(l)
            except Exception:  # noqa: BLE001
                continue
            if s["sample_id"] in seen:
                continue
            seen.add(s["sample_id"])
            by[s["prefix_id"]].append(s)

    def wins(w, l):
        """chosen beats rejected on >= 2 of 3 fidelity signals (CLIPScore, DINO-vs-GT, voxel IoU)."""
        sig = [(w.get("clip"), l.get("clip")), (w.get("dino"), l.get("dino")), (w["iou"], l["iou"])]
        sig = [(a, b) for a, b in sig if a is not None and b is not None]
        return sum(a > b for a, b in sig) >= min(2, len(sig))

    scores = open(f"{args.out_dir}/scores.jsonl", "w")
    pairs, stats = [], Counter()
    for pid, S in by.items():
        p = pool[pid]
        gt = parse(p["gt_bricks"])
        fg = feats(gt)
        for s in S:
            full = parse(p["prefix_txt"] + s["continuation_txt"])
            f = feats(full) or {}
            s["f"], s["full"] = f, full
            s["iou"] = iou(full, gt) if full else 0.0
            c = CL.get(s["sample_id"], {})
            s["clip"], s["dino"], s["clip_img"] = c.get("clip"), c.get("dino_vs_gt"), c.get("clip_img_vs_gt")
            s["long"] = (not s["eos"]) or f.get("n", 0) > args.long_ratio * fg["n"]
            s["runaway"] = (not s["eos"]) or f.get("n", 0) > args.max_ratio * fg["n"] or \
                f.get("height", 0) > fg["height"] + args.max_dh
            s["Q"] = s["iou"] - W_FILL * abs(f.get("fill", 0) - fg["fill"]) - W_HOLE * max(0, f.get("holes", 1) - fg["holes"])
            gc = GC.get(p["uid"])
            s["on_prompt"] = None if s["clip"] is None else (
                (gc is None or args.gt_clip_slack is None or s["clip"] >= gc - args.gt_clip_slack) and
                (args.abs_clip_floor is None or s["clip"] >= args.abs_clip_floor))
            s["feasible"] = bool(s["stable_strict"]) and not s["runaway"] and (s["on_prompt"] is not False) \
                and f.get("fill", 1) <= fg["fill"] + args.fill_slack
            if use_clip and s["clip"] is None:
                s["feasible"] = False                     # CLIP mode: never choose an unrendered sample
            scores.write(json.dumps(dict(sample_id=s["sample_id"], prefix_id=pid, uid=p["uid"],
                                         stable_strict=s["stable_strict"], eos=s["eos"], runaway=s["runaway"],
                                         long=s["long"], feasible=s["feasible"], on_prompt=s["on_prompt"],
                                         iou=round(s["iou"], 4), Q=round(s["Q"], 4), clip=s["clip"], dino_vs_gt=s["dino"],
                                         clip_img_vs_gt=s["clip_img"], gt_clip=gc,
                                         **{k: round(v, 4) for k, v in f.items()}, gt=fg)) + "\n")
        stats["prefixes"] += 1
        stats["n_samples"] += len(S)
        rank = (lambda s: (s["clip"] or 0) + 0.25 * s["Q"]) if use_clip else (lambda s: s["Q"])
        F = sorted([s for s in S if s["feasible"]], key=rank, reverse=True)
        stats["n_feasible"] += len(F)
        stats["n_unstable"] += sum(s["stable_strict"] is False for s in S)
        if not F:
            stats["no_feasible"] += 1
            continue
        w = F[0]
        diff = lambda a, b: 1 - iou(a["full"], b["full"]) if a["full"] and b["full"] else 1.0  # noqa: E731
        cand = {}
        U = [s for s in S if s["stable_strict"] is False and diff(w, s) >= args.min_diff]
        if U:   # unstable: closest small share to the chosen's (no "fewer 1x1" shortcut)
            cand["S"] = min(U, key=lambda s: abs(s["f"].get("small", 0) - w["f"]["small"]))
        if use_clip:
            Cc = [s for s in S if s["stable_strict"] and s is not w and s["clip"] is not None and not s["long"]
                  and w["clip"] - s["clip"] >= args.clip_margin and wins(w, s) and diff(w, s) >= args.min_diff
                  and (w["dino"] is None or s["dino"] is None or w["dino"] > s["dino"])]   # DINO agrees in sign
            if Cc:
                cand["C"] = min(Cc, key=lambda s: s["clip"])
        Ll = [s for s in S if s["long"] and s is not w and diff(w, s) >= args.min_diff]
        if Ll:
            cand["L"] = max(Ll, key=lambda s: s["n_bricks"])
        if use_clip:   # F: flatness, same CLIP band, clearly more holes or more layer-to-layer change
            Fl = [s for s in S if s["stable_strict"] and s is not w and not s["long"] and s["clip"] is not None
                  and abs(w["clip"] - s["clip"]) <= args.f_clip_band and diff(w, s) >= args.min_diff
                  and (s["f"].get("holes", 0) >= w["f"]["holes"] + args.f_holes
                       or s["f"].get("dlayer", 0) >= w["f"]["dlayer"] + args.f_dlayer)]
            if Fl:
                cand["F"] = max(Fl, key=lambda s: s["f"].get("holes", 0) - w["f"]["holes"])
        Ql = [s for s in S if s["stable_strict"] and s is not w and not s["long"] and diff(w, s) >= args.min_diff
              and (s["runaway"] or s["Q"] <= w["Q"] - args.q_margin)]
        if Ql:
            cand["Q"] = min(Ql, key=lambda s: s["Q"])
        used = set()
        for kind in types:
            if kind not in cand or len(used) >= args.max_per_prefix:
                continue
            l_ = cand[kind]
            if l_["sample_id"] in used:
                continue
            used.add(l_["sample_id"])
            stats[f"pairs_{kind}"] += 1
            pairs.append(dict(
                pair_id=f"bon_{kind}_{pid}", uid=p["uid"], variant="prefix", pair_kind=kind, caption=p["caption"],
                prefix_txt=p["prefix_txt"], chosen_txt=w["continuation_txt"], rejected_txt=l_["continuation_txt"],
                chosen_eos=w["eos"], rejected_eos=l_["eos"], n_w=w["n_new"], n_l=l_["n_new"],
                prefix_len=p["prefix_len"], iou_w=w["iou"], iou_l=l_["iou"], Q_w=w["Q"], Q_l=l_["Q"],
                clip_w=w["clip"], clip_l=l_["clip"], dino_w=w["dino"], dino_l=l_["dino"],
                stable_l=l_["stable_strict"], small_w=w["f"]["small"], small_l=l_["f"].get("small"),
                fill_w=w["f"]["fill"], fill_l=l_["f"].get("fill"), diff=round(diff(w, l_), 4),
                chosen_sample=w["sample_id"], rejected_sample=l_["sample_id"], model=w["model"]))
    # balance 1: small-brick share (odd_patterns C: "1x1 = bad" shortcut)
    def gap():
        return st.mean(x["small_w"] for x in pairs) - st.mean(x["small_l"] or 0 for x in pairs) if pairs else 0
    def lr():
        nl = [x for x in pairs if x["pair_kind"] != "L"]
        return st.mean(x["n_l"] for x in nl) / max(1e-9, st.mean(x["n_w"] for x in nl)) if nl else 1
    g0, lr0, dropped = gap(), lr(), Counter()
    while pairs and (gap() < -args.small_tol or lr() > args.len_ratio_max):
        if gap() < -args.small_tol:
            k = min(range(len(pairs)), key=lambda i: pairs[i]["small_w"] - (pairs[i]["small_l"] or 0))
            dropped["small"] += 1
        else:
            nl = [i for i, x in enumerate(pairs) if x["pair_kind"] != "L"]
            k = max(nl, key=lambda i: pairs[i]["n_l"] - pairs[i]["n_w"])
            dropped["length"] += 1
        pairs.pop(k)
    import hashlib
    held = lambda u: int(hashlib.sha1(u.encode()).hexdigest(), 16) % 1000 < 1000 * args.heldout_frac  # noqa: E731
    with open(f"{args.out_dir}/train_mix.jsonl", "w") as f, open(f"{args.out_dir}/heldout_guard.jsonl", "w") as h:
        for x in pairs:
            (h if held(x["uid"]) else f).write(json.dumps(x) + "\n")
    stats["train_pairs"] = sum(not held(x["uid"]) for x in pairs)
    stats["heldout_pairs"] = sum(held(x["uid"]) for x in pairs)
    m = lambda k: round(st.mean(x[k] for x in pairs if x[k] is not None), 4) if any(x[k] is not None for x in pairs) else None  # noqa: E731
    summ = dict(stats, args=vars(args), pairs=len(pairs), by_kind=dict(Counter(x["pair_kind"] for x in pairs)),
                small_gap_before=round(g0, 4), small_gap_after=round(gap(), 4), len_ratio_nonL_before=round(lr0, 3),
                len_ratio_nonL_after=round(lr(), 3), dropped=dict(dropped), captions=len({x["uid"] for x in pairs}),
                prefixes_with_pairs=len({x["pair_id"].split("_", 2)[2] for x in pairs}),
                mean_iou_w=m("iou_w"), mean_iou_l=m("iou_l"), mean_clip_w=m("clip_w"), mean_clip_l=m("clip_l"),
                mean_dino_w=m("dino_w"), mean_dino_l=m("dino_l"), mean_fill_w=m("fill_w"), mean_fill_l=m("fill_l"),
                denser_chosen=sum((x["fill_l"] or 0) < x["fill_w"] for x in pairs),
                longer_chosen=sum(x["n_w"] > x["n_l"] for x in pairs))
    json.dump(summ, open(f"{args.out_dir}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
