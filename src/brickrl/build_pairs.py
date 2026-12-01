"""Pair construction from rollback logs (rollback_logger.py output). NO Gurobi solves here.
(AI-generated, 2026-11-28, for rapid experiments; Ivan/Megha to review + refine. See AI_USE_LOG.md)

For each rollback k of a caption (P_k = attempt_k[:prefix_len]):
  y_l = attempt_k[len(P_k):]
  y_w = final[len(P_k):]   kept only if final is stable AND final[:len(P_k)] == P_k  (R5: a later
                           rollback can cut into P_k; then P_k has no valid y_w -> dropped)
Writes, in --out_dir, the files train_dpo.py reads (same fields as make_synthetic_pairs.py):
  pairs_seq.jsonl        prefix "",  chosen = final build,  rejected = P ⊕ y_l,   both EOS
  pairs_prefix.jsonl     prefix P,   chosen = y_w,          rejected = y_l,       both EOS
  pairs_local_m{m}.jsonl prefix P',  chosen = y_w[:m'],     rejected = y_l[:m'],  NO EOS (avoids the
                         "stop early = stable" shortcut, RQ4); m' = min(m, |y_w|, |y_l|)
  pair_stats.json        yield + drop reasons + length stats
Decisions (all flags, defaults = what we use for the pilot; write them in the report):
  * --strip_common (default on): leading bricks shared by y_w and y_l are moved into the prefix for
    prefix/local (their DPO gradient cancels anyway; for local they would waste the m-brick window).
  * --iou_delta 0.05: keep iff IoU(P⊕y_w, B*) >= IoU(P⊕y_l, B*) - delta on the complete builds;
    B* = gt_bricks from select_captions.py. Voxel IoU on the 20^3 grid, by default after the best
    x/y translation onto B* (--no_iou_align = raw IoU). pair_stats counts drops under both.
    The filter only drops a pair whose CHOSEN side is a worse shape than its rejected side; it never
    penalises long/large builds (IoU is about overlap with B*, not size).
    (Elwin's midway/shapes.py voxel_iou can replace ours; ours is plain occupancy IoU.)
  * --max_pairs_per_caption 3 (random, seeded by uid) so a few hard captions don't dominate.
  * --max_tokens 6144 (= train_dpo --max_length default): estimated 10 tokens/brick (+150 prompt);
    TRL would silently cut the end beyond max_length. 0 = no cap. Long builds are wanted (dropping
    them would push the length shortcut), so keep this == the max_length you train with.
  * --drop_empty_prefix (default off): P = empty rollbacks (every brick flagged) are counted in
    pair_stats.pairs_empty_prefix and marked prefix_empty on each triple.
  * dedupe: one log row per uid (first wins); identical (P, y_l) within a caption kept once.

Usage:
  python -m brickrl.build_pairs --rollbacks data/rollbacks_pilot.jsonl --out_dir data/pairs_pilot --m 1 5 20
"""
import argparse
import json
import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from .io_utils import read_jsonl, write_jsonl

TOK_PER_BRICK, PROMPT_TOK = 10, 150


def lines(txt: str | None) -> list[str]:
    return [ln for ln in (txt or "").split("\n") if ln.strip()]


def join(ls: list[str]) -> str:
    return "".join(ln + "\n" for ln in ls)


def occupancy(bricks_txt: str, world_dim: int = 20) -> np.ndarray:
    """Voxel occupancy without importing brickgpt (so tests run anywhere). Line = 'hxw (x,y,z)'."""
    occ = np.zeros((world_dim,) * 3, dtype=bool)
    for ln in lines(bricks_txt):
        dims, pos = ln.strip().split(" ", 1)
        h, w = map(int, dims.split("x"))
        x, y, z = map(int, pos.strip("()").split(","))
        occ[x:x + h, y:y + w, z] = True
    return occ


def voxel_iou(bricks_a_txt: str, bricks_b_txt: str, world_dim: int = 20, align: bool = False) -> float:
    """Voxel IoU. align=True: best integer (dx, dy) translation of a onto b (z fixed: both sit on the
    ground), so a correct shape built at a different spot on the 20x20 base is not penalised.
    Union = |a| + |b| - inter is shift-invariant (no cropping: shifts live on a 2*world padded grid),
    so the best shift is the one with the largest intersection = 2D cross-correlation summed over z (FFT)."""
    a, b = occupancy(bricks_a_txt, world_dim), occupancy(bricks_b_txt, world_dim)
    na, nb = int(a.sum()), int(b.sum())
    if na + nb == 0:
        return 1.0
    if not align:
        inter = int(np.logical_and(a, b).sum())
    else:
        n = 2 * world_dim
        fa = np.fft.rfft2(a.astype(float), s=(n, n), axes=(0, 1))
        fb = np.fft.rfft2(b.astype(float), s=(n, n), axes=(0, 1))
        corr = np.fft.irfft2(np.conj(fa) * fb, s=(n, n), axes=(0, 1)).sum(axis=2)
        inter = int(round(corr.max()))
    return float(inter / (na + nb - inter))


def common_prefix_len(a: list[str], b: list[str]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def build_prefix_pairs(row: dict, drops: Counter, iou_delta: float | None = 0.05,
                       max_tokens: int = 6144, drop_empty_prefix: bool = False,
                       iou_align: bool = True) -> list[dict]:
    """One raw triple (P, y_l, y_w) per valid rollback in this caption's log."""
    final = lines(row["final_txt"])
    if not row["final_stable"]:
        n = sum(a.get("prefix_len") is not None for a in row["attempts"])
        drops["no_yw_final_unstable"] += n
        return []
    gt = row.get("gt_bricks")
    use_iou = bool(gt) and iou_delta is not None
    iou_w = voxel_iou(row["final_txt"], gt, align=iou_align) if use_iou else None
    iou_w_raw = voxel_iou(row["final_txt"], gt, align=not iou_align) if use_iou else None
    out, seen = [], set()
    for a in row["attempts"]:
        L = a.get("prefix_len")
        if L is None:
            continue
        att = lines(a["attempt_txt"])
        P, y_l = att[:L], att[L:]
        if final[:L] != P:
            drops["prefix_cut_by_later_rollback"] += 1
            continue
        if L == 0 and drop_empty_prefix:
            drops["empty_prefix"] += 1
            continue
        y_w = final[L:]
        if not y_w or not y_l:
            drops["empty_side"] += 1
            continue
        if y_w == y_l:
            drops["chosen_eq_rejected"] += 1
            continue
        key = (L, tuple(y_l))
        if key in seen:
            drops["duplicate_triple"] += 1
            continue
        seen.add(key)
        if max_tokens and PROMPT_TOK + TOK_PER_BRICK * (L + max(len(y_w), len(y_l))) > max_tokens:
            drops["too_long"] += 1
            continue
        iou_l = None
        if iou_w is not None:
            iou_l = voxel_iou(a["attempt_txt"], gt, align=iou_align)
            iou_l_raw = voxel_iou(a["attempt_txt"], gt, align=not iou_align)
            # counterfactual: would the OTHER IoU mode have dropped it? (stats only)
            drops["iou_would_drop_" + ("raw" if iou_align else "aligned")] += iou_w_raw < iou_l_raw - iou_delta
            if iou_w < iou_l - iou_delta:
                drops["iou_filter_" + ("aligned" if iou_align else "raw")] += 1
                continue
        stress = a.get("brick_stress") or []
        out.append(dict(uid=str(row["uid"]), caption=row["caption"], attempt=a["attempt"],
                        prefix_empty=(L == 0), P=P, y_w=y_w, y_l=y_l, iou_w=iou_w, iou_l=iou_l,
                        first_flagged_idx=a.get("first_flagged_idx"), cuts=a.get("cuts"),
                        # stress of the rejected side's bricks in the original failed attempt (credit assignment)
                        y_l_stress=stress[L:] if stress else None))
    return out


def _base(t: dict, variant: str, k: int) -> dict:
    return dict(pair_id=f"{variant}_{t['uid']}_{t['attempt']}", uid=t["uid"], variant=variant,
                caption=t["caption"], iou_w=t["iou_w"], iou_l=t["iou_l"], attempt=t["attempt"])


def to_seq(t: dict) -> dict:
    return _base(t, "seq", 0) | dict(prefix_txt="", chosen_txt=join(t["P"] + t["y_w"]),
                                     rejected_txt=join(t["P"] + t["y_l"]), chosen_eos=True, rejected_eos=True,
                                     n_w=len(t["P"]) + len(t["y_w"]), n_l=len(t["P"]) + len(t["y_l"]),
                                     prefix_len=0)


def _stripped(t: dict, strip_common: bool):
    P, y_w, y_l = t["P"], t["y_w"], t["y_l"]
    c = common_prefix_len(y_w, y_l) if strip_common else 0
    c = min(c, len(y_w) - 1, len(y_l) - 1)   # keep >= 1 brick on each side
    return P + y_w[:c], y_w[c:], y_l[c:], c


def to_prefix(t: dict, strip_common: bool = True) -> dict:
    P, y_w, y_l, c = _stripped(t, strip_common)
    return _base(t, "prefix", 0) | dict(prefix_txt=join(P), chosen_txt=join(y_w), rejected_txt=join(y_l),
                                        chosen_eos=True, rejected_eos=True, n_w=len(y_w), n_l=len(y_l),
                                        prefix_len=len(P), n_common_stripped=c)


def to_local(t: dict, m: int, strip_common: bool = True) -> dict:
    """Truncate both sides to the first min(m, |y_w|, |y_l|) bricks; no EOS on either side."""
    P, y_w, y_l, c = _stripped(t, strip_common)
    k = min(m, len(y_w), len(y_l))
    return _base(t, f"local_m{m}", k) | dict(
        prefix_txt=join(P), chosen_txt=join(y_w[:k]), rejected_txt=join(y_l[:k]),
        chosen_eos=False, rejected_eos=False, n_w=k, n_l=k, prefix_len=len(P), n_common_stripped=c,
        full_n_w=len(y_w), full_n_l=len(y_l))


def load_rows(path: str) -> list[dict]:
    seen, rows = set(), []
    for r in read_jsonl(path):
        if str(r["uid"]) in seen:
            continue
        seen.add(str(r["uid"]))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollbacks", required=True, nargs="+", help="one or more logger outputs (shards)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--m", type=int, nargs="+", default=[5])
    ap.add_argument("--iou_delta", type=float, default=0.05, help="negative = no IoU filter")
    ap.add_argument("--max_pairs_per_caption", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=6144, help="keep == train_dpo --max_length; 0 = no cap")
    ap.add_argument("--no_iou_align", action="store_true", help="raw IoU without x/y translation alignment")
    ap.add_argument("--no_strip_common", action="store_true")
    ap.add_argument("--drop_empty_prefix", action="store_true",
                    help="drop rollbacks that cut to P=empty (EC2 gate: 41%% of first rollbacks; Gurobi flags every "
                         "brick, so no credit-assignment info). Kept by default, counted in pair_stats")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, seen = [], set()
    for f in args.rollbacks:
        for r in load_rows(f):
            if str(r["uid"]) not in seen:
                seen.add(str(r["uid"]))
                rows.append(r)
    drops = Counter()
    triples = []
    for r in rows:
        ts = build_prefix_pairs(r, drops, None if args.iou_delta < 0 else args.iou_delta, args.max_tokens,
                                args.drop_empty_prefix, not args.no_iou_align)
        rng = random.Random(args.seed * 100003 + zlib.crc32(str(r["uid"]).encode()))
        if len(ts) > args.max_pairs_per_caption:
            drops["per_caption_cap"] += len(ts) - args.max_pairs_per_caption
            ts = sorted(rng.sample(ts, args.max_pairs_per_caption), key=lambda t: t["attempt"])
        triples.extend(ts)

    strip = not args.no_strip_common
    files = {"seq": [to_seq(t) for t in triples], "prefix": [to_prefix(t, strip) for t in triples]}
    for m in args.m:
        files[f"local_m{m}"] = [to_local(t, m, strip) for t in triples]
    out = Path(args.out_dir)
    for name, rs in files.items():
        write_jsonl(out / f"pairs_{name}.jsonl", rs)
    write_jsonl(out / "triples.jsonl", triples)   # raw (P, y_w, y_l) + stress, for Gate 1

    n_rb = sum(sum(a.get("prefix_len") is not None for a in r["attempts"]) for r in rows)
    stats = dict(
        captions=len(rows), captions_final_stable=sum(bool(r["final_stable"]) for r in rows),
        rollbacks=n_rb, pairs=len(triples), captions_with_pairs=len({t["uid"] for t in triples}),
        pairs_per_caption=round(len(triples) / max(1, len(rows)), 3), drops=dict(drops),
        pairs_empty_prefix=sum(t["prefix_empty"] for t in triples),
        mean_len_P=float(np.mean([len(t["P"]) for t in triples])) if triples else None,
        mean_len_yw=float(np.mean([len(t["y_w"]) for t in triples])) if triples else None,
        mean_len_yl=float(np.mean([len(t["y_l"]) for t in triples])) if triples else None,
        mean_common_stripped=float(np.mean([p["n_common_stripped"] for p in files["prefix"]])) if triples else None,
        args=vars(args),
    )
    with open(out / "pair_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
