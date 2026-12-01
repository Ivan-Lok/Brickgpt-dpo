"""v2 (2026-11-30): context = prefix + ONLY the latest note, rejected brick inside the "#" comment (src_fb2 guard);
steps with > FB_MAX_NOTES brick rejections are skipped (inference shows no note there); --fb_repeat N duplicates fb examples.
v1 doc: Training data for the sft_feedback arm (AI-generated, 2026-11-29; see AI_USE_LOG.md), from GuardedBrickGPT event logs v2.
Feedback notes are the exact strings of guard feedback mode (connectivity_guard.feedback_text, FB_BRICK, FB_EOS).
  fb_brick : context = prefix + for every guard-rejected brick of the step, in logged order: <brick line> + note(t), where
             t = the top layer of the component that brick would cut off; target = the accepted brick.
             Kept only for clean steps, with the same rules as build_guard_pairs: not a give-up, not forced, consistent
             with the final build, accepted brick grounded in the final build.
  fb_eos   : context = prefix + EOS note(t), where t = the lowest top of the rescuable components; target = the
             synthetic support brick (build_guard_pairs.best_support). One per distinct (attempt, prefix).
  plain    : every example of --plain (the sft_repair mix: rollback + guard pairs), unchanged and with no notes, so the
             model still builds normally.
--max_prefix_ratio R (default off; pre-registered for the full-pair run, notes/preregistered_filters.md): drop fb_brick /
  fb_eos examples whose prefix has more than R x the caption's GT bricks (caption_begin meta.gt_n_bricks). The --plain
  examples come from an already filtered mix and are not touched.
Output is in the pair format (prefix_txt, chosen_txt, chosen_eos; rejected_* unused), for train_sft_repair.py.
Usage: .venv/bin/python scripts/build_feedback_sft.py --events runs/guard_harvest/raw/events_small_*.jsonl.gz \
           --plain runs/guard_harvest/mix_small/train_mix.jsonl --out runs/guard_harvest/mix_small/fb_mix.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import os
sys.path.insert(0, os.environ.get("FB_SRC", str(Path(__file__).resolve().parents[1] / "src_fb2")))  # v2 guard strings
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_guard_pairs import best_support, gt_count, load_groups, prefix_too_long, rescuable_components, txt  # noqa: E402

from brickrl.connectivity_guard import FB_MAX_NOTES, components, feedback_text, new_dead, parse  # noqa: E402


def example(variant, uid, caption, context, target, pid, **extra):
    return dict(pair_id=pid, uid=uid, variant=variant, caption=caption, prefix_txt=context, chosen_txt=target,
                rejected_txt="", chosen_eos=False, rejected_eos=False, n_w=len(target.splitlines()), n_l=0, **extra)


def build(groups, eos=True, max_prefix_ratio=None, gt_of=None):
    out, st = [], Counter()
    for g in groups:
        if g["begin"] is None or g["end"] is None:
            st["groups_incomplete"] += 1
            continue
        caption = g["begin"]["caption"]
        uid = (g["begin"].get("meta") or {}).get("uid") or g["begin"]["caption_id"]
        gt = gt_count(g["begin"], gt_of)
        if max_prefix_ratio is not None and not gt:
            raise SystemExit(f"--max_prefix_ratio needs the GT brick count of every caption; missing for {uid}")
        too_long = lambda pre: prefix_too_long(len(pre.splitlines()), gt, max_prefix_ratio)  # noqa: E731
        lines = g["end"]["output"].splitlines(keepends=True)
        grounded_final = {i for c in components(parse(g["end"]["output"])) for i in c["idx"] if c["grounded"]}
        seen = set()
        for s in g["steps"]:
            k, att, pre, a = s["step"], s["attempt"], s["prefix_bricks"], s["accepted"]
            rs = [c for c in s["cands"] if c.get("outcome") == "rejected" and c.get("reason") == "guard_dead_component"]
            if rs:
                clean = (a and not s["gave_up"] and not s["forced"] and k < len(lines) and "".join(lines[:k]) == pre
                         and lines[k] == a and k in grounded_final)
                if clean and too_long(pre):
                    st["fb_brick_skipped_prefix_ratio"] += 1
                elif clean and len(rs) > FB_MAX_NOTES:
                    st["fb_brick_skipped_over_cap"] += 1
                elif clean:
                    pb, c = parse(pre), rs[-1]                       # v2: only the latest note is in the context
                    nd = new_dead(pb, parse(c["brick"])[0])
                    ctx = pre + feedback_text(c["brick"], min(d["top"] for d in nd) if nd else 0)
                    out.append(example("fb_brick", uid, caption, ctx, a, f"fb_brick_{uid}_{g['call']}_{att}_{k}",
                                       n_rejects=len(rs), step=k))
                    st["fb_brick"] += 1
                else:
                    st["fb_brick_skipped_unclean"] += 1
            if not eos:
                continue
            if any(c.get("reason") == "eos" and (c["outcome"] == "rejected" or c.get("rescuable")) for c in s["cands"]):
                if (att, pre) in seen:
                    continue
                seen.add((att, pre))
                if too_long(pre):
                    st["fb_eos_skipped_prefix_ratio"] += 1
                    continue
                pb = parse(pre)
                rc = rescuable_components(pb)
                b, info = best_support(pb)
                if not rc or b is None:
                    st["fb_eos_no_support"] += 1
                    continue
                out.append(example("fb_eos", uid, caption, pre + feedback_text("", min(c["top"] for c in rc)),
                                   txt(b) + "\n", f"fb_eos_{uid}_{g['call']}_{att}_{k}", step=k, **info))
                st["fb_eos"] += 1
    return out, dict(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--plain", default=None, help="plain sft_repair examples (pair jsonl), added unchanged")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_eos", action="store_true")
    ap.add_argument("--exclude_pairs", default=None, help="pair jsonl whose uids are held out (e.g. heldout_guard.jsonl)")
    ap.add_argument("--fb_repeat", type=int, default=1, help="v2: write each fb example N times (upweight)")
    ap.add_argument("--max_prefix_ratio", type=float, default=None, help="pre-registered full-run filter (default off)")
    args = ap.parse_args()
    fb, st = build(load_groups(args.events), eos=not args.no_eos, max_prefix_ratio=args.max_prefix_ratio)
    st["max_prefix_ratio"] = args.max_prefix_ratio
    if args.exclude_pairs:
        held = {json.loads(ln)["uid"] for ln in open(args.exclude_pairs)}
        st["excluded_heldout"] = sum(e["uid"] in held for e in fb)
        fb = [e for e in fb if e["uid"] not in held]
    plain = [json.loads(ln) for ln in open(args.plain)] if args.plain else []
    st["plain"] = len(plain)
    st["total"] = len(fb) * args.fb_repeat + len(plain)
    with open(args.out, "w") as f:
        st["fb_repeat"] = args.fb_repeat
        for p in plain + fb * args.fb_repeat:
            f.write(json.dumps(p) + "\n")
    json.dump(st, open(args.out + ".stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
