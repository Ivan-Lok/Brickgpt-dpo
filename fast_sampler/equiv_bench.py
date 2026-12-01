"""Equivalence + speed test v2: upstream sampler vs fast_sampler (AI-generated, Claude, 2026-12-01).
Addresses review notes/speedup_review/REVIEW_20261201.md.
Part A (teacher-forced logits): 1-token feeds (upstream-like) vs fast 2-token feeds on GT brick sequences; max |d logprob|
  of the sampling distribution (mask + T) on every sampled slot; crop-then-feed vs fresh; HF generate() scores at slot 0
  vs ours (checks generation_config processors, e.g. top_p, are really off).
Part B (exact replay): the h2 harvest path (LoggingBrickGPT + guard reject cap 0 + event log + h2 height early stop),
  same seed, upstream vs fast on --k prefixes: compares output, rejection_reasons, every logged candidate (brick, temp,
  lp_s, lp_m); timings.
  PYTHONPATH=src python fast_sampler/equiv_bench.py --model runs/final/models/prefix --pool bon/prefix_pool.jsonl --k 20 --outdir fast_sampler/bench2
"""
import argparse, hashlib, json, sys, time, zlib
from collections import Counter
from pathlib import Path
import torch, transformers

sys.path.insert(0, str(Path(__file__).parent))
from fast_sampler import FastLLM, enable_fast, _slots  # noqa: E402


def part_a(m, pool, n, out):
    from brickgpt.data import max_brick_dimension
    tok = m.llm.tokenizer
    slots = _slots(m)
    T = m.temperature
    model = m.llm.model

    def lp_dist(row, k):
        sc = torch.full_like(row, float("-inf")); sc[slots[k]] = row[slots[k]] / T
        return torch.log_softmax(sc, -1)[slots[k]]

    @torch.inference_mode()
    def one_by_one(ids, prompt_len):
        from transformers.cache_utils import DynamicCache
        c = DynamicCache(); rows = []
        o = model(input_ids=torch.tensor([ids[:prompt_len]], device=m.llm.device), past_key_values=c, use_cache=True)
        rows.append(o.logits[0, -1].float())
        for t in ids[prompt_len:]:
            o = model(input_ids=torch.tensor([[t]], device=m.llm.device), past_key_values=c, use_cache=True)
            rows.append(o.logits[0, -1].float())
        return rows  # rows[j] predicts token prompt_len + j

    worst, worst_crop, gen_diff = 0.0, 0.0, None
    for p in pool[:n]:
        lines = [l for l in p["gt_bricks"].splitlines() if l.strip()][:30]
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": m.instruction_fn(p["caption"])}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")[0].tolist()
        brick_ids = []
        for l in lines:
            ids = tok.encode(l + "\n", add_special_tokens=False)
            assert len(ids) == 10, (l, ids)
            brick_ids.append(ids)
        flat = prompt + [t for b in brick_ids for t in b]
        ref = one_by_one(flat, len(prompt))
        if gen_diff is None:  # HF generate scores at slot 0 == ours?
            m_llm = m._up_llm
            _, o = m_llm(torch.tensor([prompt]), return_as_ids=True, return_dict=True, max_new_tokens=1, temperature=T,
                         top_k=None, top_p=None, logits_processor=m._build_allow_tokens_logits_processor(
                             tuple(str(i) for i in range(1, max_brick_dimension + 1)) + (tok.eos_token,)), output_scores=True)
            s = o["scores"][0][0].float()
            ours = torch.full_like(ref[0], float("-inf")); ours[slots[0]] = ref[0][slots[0]] / T
            fin = torch.isfinite(s)
            gen_diff = dict(n_finite_hf=int(fin.sum()), n_allowed=len(slots[0]),
                            max_abs=float((torch.log_softmax(s, -1)[slots[0]] - torch.log_softmax(ours, -1)[slots[0]]).abs().max()))
        L = FastLLM.__new__(FastLLM)
        L.tokenizer, L.model, L.device, L.n_forward = tok, model, m.llm.device, 0
        L.reset(prompt)
        pos = len(prompt)
        for bi, b in enumerate(brick_ids):
            row = L.next_logits
            for k in range(0, 10, 2):
                d = float((lp_dist(row, k) - lp_dist(ref[pos + k - len(prompt)], k)).abs().max())
                worst = max(worst, d)
                rows = L.feed([b[k], b[k + 1]])
                row = rows[1]
            pos += 10
            if bi == 10:  # crop test: feed 3 junk bricks, roll back; later slots are still compared to ref
                L.save_state(); saved = L.next_logits.clone()
                for jb in brick_ids[:3]:
                    for k in range(0, 10, 2):
                        L.feed([jb[k], jb[k + 1]])
                L.rollback_to_saved_state()
                worst_crop = max(worst_crop, float((L.next_logits - saved).abs().max()), float(L.n != L.cache.get_seq_length()))
    res = dict(part="A", n=n, max_abs_dlogprob_sampled_slots=worst, crop_max_abs_dlogit=worst_crop, hf_generate_slot0=gen_diff)
    print(res, flush=True)
    out.write(json.dumps(res) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--pool", required=True)
    ap.add_argument("--k", type=int, default=20); ap.add_argument("--na", type=int, default=20)
    ap.add_argument("--cap_mult", type=float, default=1.5); ap.add_argument("--height_over", type=int, default=3)
    ap.add_argument("--outdir", required=True); ap.add_argument("--skip_b", action="store_true")
    a = ap.parse_args()
    od = Path(a.outdir); od.mkdir(parents=True, exist_ok=True)
    from brickgpt.data import BrickStructure
    from brickgpt.models import BrickGPTConfig
    from brickrl.connectivity_guard import make_guarded_class
    from brickrl.rollback_logger import LoggingBrickGPT
    from brickrl.run_baseline import SETTINGS
    G = make_guarded_class(base=LoggingBrickGPT)
    m = G(BrickGPTConfig(model_name_or_path=a.model, use_gurobi=True, **SETTINGS["rs"]),
          stability_tol=1e-6, guard_mode="reject", guard_max_rejections=0)
    m._up_llm = m.llm
    pool = sorted((json.loads(l) for l in open(a.pool)), key=lambda p: p["order"])
    out = open(od / "results.jsonl", "a", buffering=1)
    out.write(json.dumps(dict(fast_sampler_sha=hashlib.sha256(open(Path(__file__).parent / "fast_sampler.py", "rb").read()).hexdigest(),
                              gen_config=m.llm.model.generation_config.to_dict(), argv=sys.argv)) + "\n")
    part_a(m, pool, a.na, out)
    if a.skip_b:
        return

    # h2 height early stop wrapper (copy of harvest2/h2_sample.py)
    _orig = m.generate_brick_with_rejection_sampling
    m._h2_limit = None; m._h2_stopped = None

    def _gen(prompt=None, bricks=None):
        lim = m._h2_limit
        if lim is not None and bricks is not None and len(bricks):
            h = max(b.z for b in bricks.bricks) + 1
            if h > lim:
                m._h2_stopped = "height"; m._log("early_stop", reason="height", height=h, limit=lim, n_bricks=len(bricks))
                return "", Counter()
        return _orig(prompt, bricks=bricks)
    m.generate_brick_with_rejection_sampling = _gen

    def run(mode, p):
        sid = f"{p['prefix_id']}_0"
        seed = zlib.crc32(sid.encode()) % 100003
        start = BrickStructure.from_txt(p["prefix_txt"]) if p["prefix_txt"].strip() else BrickStructure([])
        m.max_bricks = int(min(2000, p["prefix_len"] + a.cap_mult * p["gt_n"] + 20))
        m._h2_limit = (p["gt_height"] + a.height_over) if p.get("gt_height") else None
        m._h2_stopped = None
        m.guard_stats.clear(); m._score_cache.clear(); m._raw_cache.clear()
        m._ev_call += 1; m._ev_attempt = -1; m._ev_caption_id = sid
        transformers.set_seed(seed)
        torch.cuda.synchronize(); t0 = time.time()
        bricks, rr = m._generate_structure(p["caption"], starting_bricks=start)
        torch.cuda.synchronize(); dt = time.time() - t0
        n_new = len(bricks) - len(start)
        att = n_new + 1 + sum(v for k, v in rr.items() if not k.startswith("stats"))
        return dict(mode=mode, sid=sid, txt=bricks.to_txt(), rr=dict(rr), stop=m._h2_stopped, n_new=n_new,
                    attempts=att, sec=round(dt, 2), s_per_att=round(dt / att, 4))

    pk = pool[: a.k]
    res = {}
    for mode in ("upstream", "fast_fp32"):
        if mode == "fast_fp32":
            enable_fast(m)
        m.enable_event_log(str(od / f"events_{mode}.jsonl"), static=dict(mode=mode))
        for p in pk:
            r = run(mode, p); res[(mode, r["sid"])] = r
            print({k: v for k, v in r.items() if k != "txt"}, flush=True)
        m._ev.close()

    def cands(path):
        d = {}
        for l in open(path):
            e = json.loads(l)
            if e.get("event") == "step":
                d.setdefault(e["caption_id"], []).extend(
                    (c.get("brick"), c.get("temp"), c.get("lp_s"), c.get("lp_m"), c.get("reason"), c.get("outcome"))
                    for c in e.get("cands", e.get("candidates", [])))
        return d
    cu, cf = cands(od / "events_upstream.jsonl"), cands(od / "events_fast_fp32.jsonl")
    n_same = 0; tu = tf = au = af = 0.0
    for p in pk:
        sid = f"{p['prefix_id']}_0"; u, f = res[("upstream", sid)], res[("fast_fp32", sid)]
        A, B = u["txt"].splitlines(), f["txt"].splitlines()
        same = A == B and u["rr"] == f["rr"] and u["stop"] == f["stop"]
        CU, CF = cu.get(sid, []), cf.get(sid, [])
        first_c = next((i for i, (x, y) in enumerate(zip(CU, CF)) if x[0] != y[0] or x[1] != y[1] or x[4:] != y[4:]), None)
        lpd = max([max(abs((x[2] or 0) - (y[2] or 0)), abs((x[3] or 0) - (y[3] or 0)))
                   for x, y in zip(CU[:first_c], CF[:first_c])] or [0])
        n_same += same
        tu += u["sec"]; tf += f["sec"]; au += u["attempts"]; af += f["attempts"]
        r = dict(part="B", sid=sid, identical=same, n_cands=(len(CU), len(CF)), first_cand_diff=first_c,
                 max_lp_diff_before=round(lpd, 5), first_brick_diff=next((i for i, (x, y) in enumerate(zip(A, B)) if x != y), None),
                 sec=(u["sec"], f["sec"]), att=(u["attempts"], f["attempts"]),
                 diverging_cands=(CU[first_c], CF[first_c]) if first_c is not None else None)
        out.write(json.dumps(r) + "\n"); print(r, flush=True)
    s = dict(part="B_summary", identical=f"{n_same}/{len(pk)}", s_per_att_upstream=round(tu / au, 4),
             s_per_att_fast=round(tf / af, 4), speedup=round((tu / au) / (tf / af), 2), n_forward_fast=m.llm.n_forward)
    out.write(json.dumps(s) + "\n"); print(s, flush=True)


if __name__ == "__main__":
    main()
