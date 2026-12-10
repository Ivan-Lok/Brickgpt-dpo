#!/usr/bin/env python3
"""CLIPScore and CLIP / DINOv2 image similarity of every rendered build. (AI-generated, 2026-11-30; Ivan to review)

Definitions as in AvaLovelace1/BrickGPT-experiments@7c3cce4 (clip_eval.py, img_similarity.py, evaluate.py):
  clip            openai-clip ViT-B/32 CLIPScore = max(cos(image, text), 0), w = 1; text "A LEGO model of: <caption>";
                  Resize(224, bicubic) + CenterCrop + CLIP normalisation; fp16 on CUDA.
  clip_img_vs_gt  HF openai/clip-vit-base-patch32 get_image_features, (cos(build, GT render) + 1) / 2
  dino_vs_gt      HF facebook/dinov2-base last_hidden_state flattened (all tokens), (cos(build, GT render) + 1) / 2
  Excluded (blank) as there: builds with collisions or no bricks (also: unparsable text, missing render).
<caption> is the eval row's "caption": that is what run_baseline passed to every model. The prompt text inside the
row's "messages" is a different caption of the same object (all 131 rows), so it is not used here.

  python clip_eval/metrics.py                          # on the box, after render_all.py
  python clip_eval/metrics.py --mock --out /tmp/x      # logic test: fake features, no models, no renders needed
Writes per_caption.csv, per_build.jsonl, summary.md and summary.json into a new folder (never overwrites)."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from render_all import EVAL, ROOT, build_text, eval_rows, sources

METRICS = ("clip", "dino_vs_gt", "clip_img_vs_gt")
SUBSETS = {"all": None, ">1.5x GT": 1.5, ">2x GT": 2.0}
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def clip_prompt(caption):
    return f"A LEGO model of: {caption}"


class RealEmbedder:
    """Image keys are PNG paths."""

    def __init__(self, batch=32):
        import torch
        self.torch, self.batch = torch, batch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._clip = self._hf = None
        self._cache = {}

    def clipscore(self, paths, captions):
        import clip
        from PIL import Image
        from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
        torch = self.torch
        if self._clip is None:
            model, _ = clip.load("ViT-B/32", device=self.device, jit=False)
            self._clip = model.eval()
        pre = Compose([Resize(224, interpolation=Image.BICUBIC), CenterCrop(224), lambda im: im.convert("RGB"),
                       ToTensor(), Normalize(CLIP_MEAN, CLIP_STD)])
        img, txt = [], []
        with torch.no_grad():
            for i in range(0, len(paths), self.batch):
                x = torch.stack([pre(Image.open(p)) for p in paths[i:i + self.batch]]).to(self.device)
                if self.device == "cuda":
                    x = x.to(torch.float16)
                img.append(self._clip.encode_image(x).cpu().numpy())
                tok = clip.tokenize(captions[i:i + self.batch], truncate=True).to(self.device)
                txt.append(self._clip.encode_text(tok).cpu().numpy())
        img, txt = np.vstack(img), np.vstack(txt)
        img = img / np.sqrt(np.sum(img ** 2, axis=1, keepdims=True))
        txt = txt / np.sqrt(np.sum(txt ** 2, axis=1, keepdims=True))
        return np.clip(np.sum(img * txt, axis=1), 0, None).astype(float)

    def _features(self, kind, paths):
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
        torch = self.torch
        if self._hf is None:
            self._hf = {}
        if kind not in self._hf:
            name = "openai/clip-vit-base-patch32" if kind == "clip_img" else "facebook/dinov2-base"
            self._hf[kind] = (AutoImageProcessor.from_pretrained(name, use_fast=True),
                              AutoModel.from_pretrained(name).to(self.device).eval())
        proc, model = self._hf[kind]
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), self.batch):
                inputs = proc(images=[Image.open(p) for p in paths[i:i + self.batch]], return_tensors="pt").to(self.device)
                if kind == "clip_img":
                    f = model.get_image_features(**inputs)
                else:
                    f = model(**inputs).last_hidden_state
                    f = f.reshape(f.shape[0], -1)
                out.append(f.cpu())
        return torch.cat(out)

    def similarity(self, kind, paths, gt_paths):
        missing = [p for p in dict.fromkeys(gt_paths) if (kind, p) not in self._cache]
        if missing:  # GT features are reused by every model
            for p, f in zip(missing, self._features(kind, missing)):
                self._cache[(kind, p)] = f
        a = self._features(kind, paths)
        b = self.torch.stack([self._cache[(kind, p)] for p in gt_paths])
        return ((self.torch.cosine_similarity(a, b) + 1) / 2).numpy().astype(float)


class MockEmbedder:
    """Deterministic fake features for testing the table logic. Image keys are the build's LDR text."""

    @staticmethod
    def _vec(key):
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(16)
        return v / np.linalg.norm(v)

    def clipscore(self, keys, captions):
        return np.array([max(float(self._vec(k) @ self._vec(c)), 0.0) for k, c in zip(keys, captions)])

    def similarity(self, kind, keys, gt_keys):
        return np.array([(float(self._vec(kind + k) @ self._vec(kind + g)) + 1) / 2 for k, g in zip(keys, gt_keys)])


def build_info(text):
    """(n_bricks, exclusion reason or None, ldr text or None)."""
    from brickgpt.data import BrickStructure
    try:
        b = BrickStructure.from_txt(text)
    except Exception:
        return None, "parse_error", None
    if len(b) == 0:
        return 0, "empty", None
    if b.has_collisions():
        return len(b), "collision", None
    try:
        return len(b), None, b.to_ldr()
    except ValueError:
        return len(b), "ldr_error", None


def per_build(r):
    """One per_build.jsonl line (one build of one model; "GT" = the ground-truth build, scored against its own caption).
    Scores are null where the build was excluded (reason in "excluded"); stable@0 comes from the run's failures.json
    (null for GT, which has none)."""
    return {"object_id": r["object_id"], "model": "GT" if r["model"] == "gt" else r["model"],
            "clip_text": r["clip"], "clip_img_vs_gt": r["clip_img_vs_gt"], "dino_vs_gt": r["dino_vs_gt"],
            "stable@0": None if r["stable"] is None else bool(r["stable"]),
            "n_bricks": r["n_bricks"], "gt_bricks": r["gt_bricks"], "excluded": r["_excluded"]}


def boot_ci(x, n_boot, seed):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def stats(x, n_boot, seed):
    return {"n": len(x), "mean": float(np.mean(x)) if len(x) else None, "ci95": boot_ci(x, n_boot, seed)}


def summarize(table, models, ref, n_boot=10000, seed=0):
    """table[(model, oid)] = row dict. Mean per model with bootstrap CI and paired diff vs ref on the same caption,
    on all captions and on the captions where THAT model's build is longer than k x GT."""
    out = {}
    for subset, k in SUBSETS.items():
        out[subset] = {}
        for m in models:
            if m == "gt" and k is not None:
                continue
            ids = [o for (mm, o), r in table.items() if mm == m and
                   (k is None or (r["n_bricks"] is not None and r["n_bricks"] > k * r["gt_bricks"]))]
            entry = {"captions_in_subset": len(ids)}
            for met in METRICS:
                vals = [table[(m, o)][met] for o in ids if table[(m, o)][met] is not None]
                entry[met] = stats(vals, n_boot, seed)
                if m not in (ref, "gt") and ref in models:
                    both = [o for o in ids if table[(m, o)][met] is not None and
                            table.get((ref, o), {}).get(met) is not None]
                    entry[f"{met}_minus_{ref}"] = stats([table[(m, o)][met] - table[(ref, o)][met] for o in both],
                                                        n_boot, seed)
            out[subset][m] = entry
    return out


def fmt(s):
    if not s or s["mean"] is None:
        return "–"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] (n={s['n']})"


def markdown(summary, ref):
    lines = ["# CLIP / DINOv2 on renders (higher = closer to caption / GT render)", ""]
    for subset, models in summary.items():
        lines += [f"## {subset}" + ("" if subset == "all" else " (captions where that model's build exceeds it)"), "",
                  "| model | captions | " + " | ".join(f"{m} | {m} − {ref}" for m in METRICS) + " |",
                  "|---|---|" + "---|---|" * len(METRICS)]
        for name, e in models.items():
            cells = []
            for met in METRICS:
                cells += [fmt(e[met]), fmt(e.get(f"{met}_minus_{ref}"))]
            lines.append(f"| {name} | {e['captions_in_subset']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("Bootstrap 95% CI over captions (paired for the differences). Long-build subsets are chosen by the "
                 "model's own output, so they are descriptive, not a controlled comparison.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=EVAL)
    ap.add_argument("--renders", default="runs/clip_eval/renders")
    ap.add_argument("--out", default="runs/clip_eval/results")
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--add", action="append", default=[])
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ref", default="prefix", help="paired reference model")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--mock", action="store_true", help="fake features (logic test only)")
    args = ap.parse_args(argv)
    rows, src = eval_rows(args.eval, args.limit), sources(args)
    renders = ROOT / args.renders
    table, excluded = {}, {}
    gt_key = {}
    for row in rows:
        oid = row["object_id"]
        n, reason, ldr = build_info(build_text("gt", None, row))
        gt_key[oid] = (n, reason, ldr if args.mock else str(renders / "gt" / f"{oid}.png"))
    for model, folder in src.items():
        fail = ROOT / folder / "failures.json" if folder else None
        stable = ({r["object_id"]: r.get("stable@0") for r in json.load(open(fail))["builds"]}
                  if fail and fail.exists() else {})
        for row in rows:
            oid = row["object_id"]
            text = build_text(model, folder, row)
            n, reason, ldr = (None, "missing_generation", None) if text is None else build_info(text)
            key = None
            if reason is None:
                key = ldr if args.mock else str(renders / model / f"{oid}.png")
                if not args.mock and not Path(key).exists():
                    reason, key = "no_render", None
            if reason:
                excluded.setdefault(model, {}).setdefault(reason, []).append(oid)
            table[(model, oid)] = {"model": model, "object_id": oid, "n_bricks": n, "gt_bricks": gt_key[oid][0],
                                   "stable": None if stable.get(oid) is None else int(stable[oid]),
                                   "clip": None, "dino_vs_gt": None, "clip_img_vs_gt": None,
                                   "_key": key, "_caption": clip_prompt(row["caption"]), "_excluded": reason}
    embed = MockEmbedder() if args.mock else RealEmbedder(args.batch)
    for model in src:
        todo = [r for (m, _), r in table.items() if m == model and r["_key"] is not None]
        if not todo:
            continue
        for r, v in zip(todo, embed.clipscore([r["_key"] for r in todo], [r["_caption"] for r in todo])):
            r["clip"] = float(v)
        if model != "gt":
            pairs = [r for r in todo if gt_key[r["object_id"]][1] is None and
                     (args.mock or Path(gt_key[r["object_id"]][2]).exists())]
            if pairs:
                gts = [gt_key[r["object_id"]][2] for r in pairs]
                for metric, kind in (("clip_img_vs_gt", "clip_img"), ("dino_vs_gt", "dino")):
                    for r, v in zip(pairs, embed.similarity(kind, [r["_key"] for r in pairs], gts)):
                        r[metric] = float(v)
        print(f"{model}: scored {len(todo)} builds", flush=True)

    out = ROOT / args.out
    if out.exists():
        out = out.with_name(out.name + time.strftime("_%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True)
    cols = ["model", "object_id", "n_bricks", "gt_bricks", "stable", "clip", "dino_vs_gt", "clip_img_vs_gt"]
    with open(out / "per_caption.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(table.values())
    with open(out / "per_build.jsonl", "w") as f:
        f.writelines(json.dumps(per_build(r)) + "\n" for r in table.values())
    summary = summarize(table, list(src), args.ref, args.bootstrap)
    meta = {"sources": src, "eval": args.eval, "renders": args.renders, "mock": args.mock, "ref": args.ref,
            "excluded": {m: {k: len(v) for k, v in d.items()} for m, d in excluded.items()}, "excluded_ids": excluded}
    json.dump({"meta": meta, "summary": summary}, open(out / "summary.json", "w"), indent=1)
    (out / "summary.md").write_text(("**MOCK FEATURES: numbers are meaningless**\n\n" if args.mock else "") +
                                    markdown(summary, args.ref))
    print(f"wrote {out}/per_caption.csv, summary.md, summary.json | excluded: {meta['excluded']}")
    return out


if __name__ == "__main__":
    main()
