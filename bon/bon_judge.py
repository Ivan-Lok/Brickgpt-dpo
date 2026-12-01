"""Pairwise VLM judge for best-of-N pairs + contact sheets (AI-generated, Claude, 2026-11-30; see AI_USE_LOG.md).

  python bon_judge.py deepseek --pairs <dir>/train_mix.jsonl <dir>/heldout_guard.jsonl --renders <renders/bon> \
      --gt_renders <renders/gt> --out <dir>/judge_deepseek.jsonl
     For every pair: images = GT render, build 1, build 2 (+ caption). Asked twice (chosen first / rejected first).
     Model deepseek-flash, thinking disabled, one-letter answer (1 / 2 / T = tie). Rejected builds without a render
     (unstable S / over-long L pairs) are rendered by matplotlib voxels from the logged text (--voxel_fallback).
  python bon_judge.py abs --samples <samples*.jsonl> ... --out <dir>/judge_abs.jsonl
     Absolute check per sample (GT image + build image + caption -> Y / N / U), every sample of every prompt.
  python bon_judge.py decide --pairs ... --abs judge_abs.jsonl --judge judge_deepseek.jsonl --out_dir <dir>
     keep  = chosen abs Y AND both orders pick chosen;  drop = chosen abs not Y (incl. both builds N/U);
     escalate (Claude sheets) = whole prompt if >50% of its samples are N/U, else pairs with a U answer or
     order disagreement. Writes decided.jsonl (pair + decision + reason), keep.jsonl, escalate.jsonl, summary.
  python bon_judge.py sheets --pairs ... --renders ... --gt_renders ... --out_dir <dir>/sheets [--swap]
     Contact sheets of 4 pairs per image: GT | A | B per row, caption on top, A/B order random (seeded), key in
     sheets/key.json. For the in-session Claude review.
Every raw answer is logged.
"""
import argparse
import base64
import io
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAT = re.compile(r"(\d+)x(\d+) \((\d+),(\d+),(\d+)\)")
Q = ('Image 1: a human-made reference LEGO model of: "{cap}".\n'
     'Images 2 and 3: two generated LEGO models for the same caption.\n'
     'Which generated model better matches the caption AND the distinctive features of the reference (e.g. armrests, '
     'connected base, offset or layered top, high back, number and placement of legs)? A model that keeps these '
     'specific features but is slightly messy beats a clean but generic object that lacks them. Also penalize '
     'detached pieces, solid boxes, blobs and runaway towers.\n'
     'Answer with ONE character only: 2, 3, T if they are equally good, or U if NEITHER is a recognizable version of '
     'the caption (or you cannot tell).')
QA = ('Image 1: a human-made reference LEGO model of: "{cap}".\n'
      'Image 2: a generated LEGO model for the same caption.\n'
      'Does image 2 have the MAIN defining parts of this object as named in the caption / visible in the reference '
      '(e.g. armrests, high back, number and shape of legs, offset top, base type)? The reference is the authority: if '
      'the reference itself lacks a part the caption names, do not require it. Differences in style or minor details '
      '(number of layers, thickness, slat count, exact proportions) are fine = Y. A main defining part missing, or a '
      'solid box, blob, broken open frame, detached pieces or runaway tower = N.\n'
      'Answer on ONE line: "Y", or "N: <the main part that is missing or the defect>", or "U" if you cannot tell.')


def voxel_png(txt, size=320):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    bs = [tuple(map(int, m.groups())) for m in PAT.finditer(txt)]
    Z = max(b[4] for b in bs) + 1
    g = np.zeros((20, 20, Z), bool)
    for h, w, x, y, z in bs:
        g[x:x + h, y:y + w, z] = True
    fig = plt.figure(figsize=(size / 80, size / 80), dpi=80)
    ax = fig.add_subplot(projection="3d")
    ax.voxels(g, facecolors="#c8c86a", edgecolor="#88883a", linewidth=0.2)
    ax.set_box_aspect((20, 20, max(Z, 4)))
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def img_bytes(sample_id, renders, full_txt):
    p = Path(renders) / f"{sample_id}.png"
    if p.exists():
        from PIL import Image
        im = Image.open(p).convert("RGB").resize((256, 256))
        b = io.BytesIO()
        im.save(b, format="PNG")
        return b.getvalue(), "render"
    return voxel_png(full_txt), "voxel"


def load_pairs(files):
    out = []
    for f in files:
        out += [json.loads(l) for l in open(f)]
    return out


MODE = os.environ.get("BON_JUDGE_MODE", "nothink")


def deepseek(content, key):
    d = dict(model="deepseek-flash", messages=[dict(role="user", content=content)])
    if MODE == "nothink":
        d.update(max_tokens=20, thinking=dict(type="disabled"))
    else:                                   # "low": short reasoning first, then the answer
        d.update(max_tokens=4000, reasoning_effort="low")
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(d).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    for a in range(3):
        try:
            x = json.load(urllib.request.urlopen(req, timeout=120))
            return (x["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
            time.sleep(3 * (a + 1))
    return "ERROR " + err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["deepseek", "sheets", "abs", "decide"])
    ap.add_argument("--pairs", nargs="+", default=[])
    ap.add_argument("--samples", nargs="+", default=[])
    ap.add_argument("--abs", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--esc_frac", type=float, default=0.5)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--renders", default=None)
    ap.add_argument("--gt_renders", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per_sheet", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pool = {json.loads(l)["prefix_id"]: json.loads(l) for l in open(args.pool)}
    pairs = load_pairs(args.pairs)

    def imgs(x):
        pref = pool[x["pair_id"].split("_", 2)[2]]["prefix_txt"]
        w, sw = img_bytes(x["chosen_sample"], args.renders, pref + x["chosen_txt"])
        l, sl = img_bytes(x["rejected_sample"], args.renders, pref + x["rejected_txt"])
        g = Path(args.gt_renders) / f"{x['uid']}.png"
        gb = None
        if g.exists():
            from PIL import Image
            b = io.BytesIO()
            Image.open(g).convert("RGB").resize((256, 256)).save(b, format="PNG")
            gb = b.getvalue()
        else:
            gb = voxel_png(pool[x["pair_id"].split("_", 2)[2]]["gt_bricks"])
        return gb, w, l, sw, sl

    def gt_img(uid, prefix_id):
        g = Path(args.gt_renders) / f"{uid}.png"
        if g.exists():
            from PIL import Image
            b = io.BytesIO()
            Image.open(g).convert("RGB").resize((256, 256)).save(b, format="PNG")
            return b.getvalue()
        return voxel_png(pool[prefix_id]["gt_bricks"])

    def letter(a, allowed):
        a = a.strip().upper()
        return (re.findall(f"[{allowed}]", a[-3:]) or re.findall(f"[{allowed}]", a) or ["?"])[-1]

    def first_letter(a):
        t = a.strip().strip('"').upper()
        return t[0] if t and t[0] in "YNU" else letter(a, "YNU")

    if args.mode == "abs":
        key = os.environ["DEEPSEEK_API_KEY"]
        b64 = lambda b: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}  # noqa: E731
        rows = []
        for f in args.samples:
            rows += [json.loads(l) for l in open(f)]
        cache = [json.loads(l) for l in open(args.abs)] if args.abs and os.path.exists(args.abs) else []
        seen, uniq = {c["sample_id"] for c in cache if not c["raw"].startswith("ERROR")}, []
        cache = [c for c in cache if c["sample_id"] in seen]
        for r in rows:
            if r["sample_id"] not in seen:
                seen.add(r["sample_id"])
                uniq.append(r)

        def one_abs(r):
            p = pool[r["prefix_id"]]
            im, src = img_bytes(r["sample_id"], args.renders, p["prefix_txt"] + r["continuation_txt"])
            t0 = time.time()
            a = deepseek([{"type": "text", "text": QA.format(cap=r["caption"])}, b64(gt_img(r["uid"], r["prefix_id"])),
                          b64(im)], key)
            return dict(sample_id=r["sample_id"], prefix_id=r["prefix_id"], uid=r["uid"], img=src,
                        stable_strict=r.get("stable_strict"), raw=a, abs=first_letter(a), missing=a.split(":", 1)[1].strip()[:120] if ":" in a else "",
                        s=round(time.time() - t0, 2))

        with ThreadPoolExecutor(args.workers) as ex, open(args.out, "w") as f:
            out = cache + list(ex.map(one_abs, uniq))
            for r in out:
                f.write(json.dumps(r) + "\n")
        from collections import Counter
        print(json.dumps(dict(n=len(out), abs=Counter(r["abs"] for r in out),
                              abs_stable=Counter(r["abs"] for r in out if r["stable_strict"]))))
        return

    if args.mode == "decide":
        from collections import Counter, defaultdict
        ab = {r["sample_id"]: r for r in map(json.loads, open(args.abs))}
        jd = {r["pair_id"]: r for r in map(json.loads, open(args.judge))} if args.judge else {}
        per_uid = defaultdict(list)
        for r in ab.values():
            per_uid[r["uid"]].append(r["abs"] != "Y")
        bad_uid = {u for u, v in per_uid.items() if sum(v) / len(v) > args.esc_frac}
        os.makedirs(args.out_dir, exist_ok=True)
        dec = []
        for x in pairs:
            ac = ab.get(x["chosen_sample"], {}).get("abs", "?")
            ar = ab.get(x["rejected_sample"], {}).get("abs", "?")
            j = jd.get(x["pair_id"])
            picks = [j[f"order_{o}"]["pick"] for o in ("wl", "lw")] if j else []
            if x["uid"] in bad_uid:
                d, why = "escalate", "prompt_mostly_unrecognizable"
            elif ac != "Y":
                d, why = "drop", "both_not_fulfilling" if ar != "Y" else "chosen_not_fulfilling"
            elif not j:
                d, why = "escalate", "no_pairwise_judge"
            elif picks == ["chosen", "chosen"]:
                d, why = "keep", "abs_Y_and_both_orders"
            elif "tie" in picks or "?" in picks or any(j[f"order_{o}"]["raw"].strip().upper().endswith("U")
                                                         for o in ("wl", "lw")):
                d, why = "escalate", "pairwise_U_or_tie"
            elif picks == ["rejected", "rejected"]:
                d, why = "escalate", "judge_prefers_rejected"
            else:
                d, why = "escalate", "order_disagree"
            dec.append(dict(x, judge_decision=d, judge_reason=why, abs_chosen=ac, abs_rejected=ar, pair_picks=picks))
        for name, keep in (("decided", None), ("keep", "keep"), ("escalate", "escalate")):
            with open(Path(args.out_dir) / f"{name}.jsonl", "w") as f:
                for r in dec:
                    if keep is None or r["judge_decision"] == keep:
                        f.write(json.dumps(r) + "\n")
        summ = dict(n=len(dec), decision=Counter(r["judge_decision"] for r in dec),
                    reason=Counter(r["judge_reason"] for r in dec),
                    by_kind={f"{k}:{d}": n for (k, d), n in Counter((r["pair_kind"], r["judge_decision"]) for r in dec).items()},
                    prompts=len(per_uid), prompts_escalated=len(bad_uid))
        json.dump(summ, open(Path(args.out_dir) / "decide_summary.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
        return

    if args.mode == "deepseek":
        key = os.environ["DEEPSEEK_API_KEY"]
        b64 = lambda b: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}  # noqa: E731

        def one(x):
            gb, w, l, sw, sl = imgs(x)
            res = {}
            for order, (i2, i3) in (("wl", (w, l)), ("lw", (l, w))):
                t0 = time.time()
                a = deepseek([{"type": "text", "text": Q.format(cap=x["caption"])}, b64(gb), b64(i2), b64(i3)], key)
                c = (re.findall(r"[23TU]", a.strip().upper()[-3:]) or re.findall(r"[23TU]", a.upper()) or ["?"])[-1]
                pick = {"2": "chosen" if order == "wl" else "rejected", "3": "rejected" if order == "wl" else "chosen",
                        "T": "tie", "U": "unjudgeable"}.get(c, "?")
                res[order] = dict(raw=a, pick=pick, s=round(time.time() - t0, 2))
            agree = res["wl"]["pick"] == "chosen" and res["lw"]["pick"] == "chosen"
            return dict(pair_id=x["pair_id"], pair_kind=x.get("pair_kind"), img_chosen=sw, img_rejected=sl,
                        both_orders_chosen=agree, **{f"order_{k}": v for k, v in res.items()})

        with ThreadPoolExecutor(args.workers) as ex, open(args.out, "w") as f:
            rows = list(ex.map(one, pairs))
            for r in rows:
                f.write(json.dumps(r) + "\n")
        from collections import Counter
        by = Counter((r["pair_kind"], r["both_orders_chosen"]) for r in rows)
        print(json.dumps(dict(n=len(rows), agree=sum(r["both_orders_chosen"] for r in rows),
                              by_kind={f"{k}:{v}": n for (k, v), n in by.items()},
                              errors=sum(r["order_wl"]["raw"].startswith("ERROR") for r in rows)), indent=1))
        return

    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    T, key = 256, {}
    for s0 in range(0, len(pairs), args.per_sheet):
        chunk = pairs[s0:s0 + args.per_sheet]
        sheet = Image.new("RGB", (3 * T + 40, len(chunk) * (T + 44)), "white")
        d = ImageDraw.Draw(sheet)
        for r, x in enumerate(chunk):
            gb, w, l, _, _ = imgs(x)
            flip = rng.random() < 0.5
            a, b = (l, w) if flip else (w, l)
            num = s0 + r + 1
            key[num] = dict(pair_id=x["pair_id"], A="rejected" if flip else "chosen")
            y0 = r * (T + 44)
            d.text((4, y0 + 2), f"#{num}: {x['caption'][:110]}", fill="black", font=font)
            for j, (lab, im) in enumerate((("GT", gb), ("A", a), ("B", b))):
                sheet.paste(Image.open(io.BytesIO(im)).convert("RGB").resize((T, T)), (j * (T + 20), y0 + 40))
                d.text((j * (T + 20) + 4, y0 + 22), lab, fill="red", font=font)
        sheet.save(Path(args.out_dir) / f"sheet_{s0 // args.per_sheet:03d}.png")
    json.dump(key, open(Path(args.out_dir) / "key.json", "w"), indent=1)
    print(f"{(len(pairs) + args.per_sheet - 1) // args.per_sheet} sheets -> {args.out_dir}")


if __name__ == "__main__":
    main()
