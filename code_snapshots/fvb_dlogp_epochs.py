"""Per-epoch Δlogp vs ep2 on held-out pairs (AI-generated, Claude cloud Controller, 2026-12-01; Fable 2 request).
Same tokenization/logp as harvest2/ep4_dlogp.py. Ref (ep2) computed once; each epoch checkpoint (LoRA adapter on ep2) loaded
and merged in memory. Optional: MERGE_DIR=<dir> saves each merged epoch model to <dir>/epK (2.5 GB each).
usage: fvb_dlogp_epochs.py <ref_model> <heldout_pairs.jsonl> <out.json> <ckpt_dir> [<ckpt_dir> ...]   env DEVICE (cuda), LIMIT"""
import json, os, sys, time, torch
from peft import AutoPeftModelForCausalLM
from brickrl.train_dpo import load_sft, make_tokenize_fn
REF, PAIRS, OUT, CKPTS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
dev = os.environ.get("DEVICE", "cuda"); lim = int(os.environ.get("LIMIT", "0")) or None

@torch.no_grad()
def lps(model, toks):
    out = []
    for t in toks:
        r = []
        for comp in (t["chosen_ids"], t["rejected_ids"]):
            ids = torch.tensor([t["prompt_ids"] + comp], device=dev)
            lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
            r.append(float(lp.gather(1, ids[0, 1:][:, None])[:, 0][len(t["prompt_ids"]) - 1:].sum()))
        out.append(r)
    return out

t0 = time.time()
pairs = [json.loads(l) for l in open(PAIRS) if l.strip()][:lim]
ref, tok = load_sft(REF); ref.to(dev).eval()
toks = [make_tokenize_fn(tok)(p) for p in pairs]
l0 = lps(ref, toks); del ref; torch.cuda.empty_cache() if dev == "cuda" else None
nc = [len(t["chosen_ids"]) for t in toks]; nr = [len(t["rejected_ids"]) for t in toks]
res = dict(reference=REF, pairs=PAIRS, n_pairs=len(pairs), epochs=[], ref_lp=l0)
for ck in CKPTS:
    t1 = time.time()
    if os.path.exists(os.path.join(ck, "adapter_config.json")):
        m = AutoPeftModelForCausalLM.from_pretrained(ck, torch_dtype=torch.bfloat16).merge_and_unload().to(dev).eval()
    else:  # full merged model (e.g. ep4), loaded the same way as the reference
        m = load_sft(ck)[0].to(dev).eval()
    l1 = lps(m, toks)
    if os.environ.get("MERGE_DIR"):
        d = os.path.join(os.environ["MERGE_DIR"], os.path.basename(ck.rstrip("/"))); m.save_pretrained(d); tok.save_pretrained(d)
    del m; torch.cuda.empty_cache() if dev == "cuda" else None
    dc = [(a[0] - b[0]) / max(1, n) for a, b, n in zip(l1, l0, nc)]; dr = [(a[1] - b[1]) / max(1, n) for a, b, n in zip(l1, l0, nr)]
    n = len(dc)
    e = dict(ckpt=ck, mean_dlogp_chosen_per_token=sum(dc) / n, mean_dlogp_rejected_per_token=sum(dr) / n,
             median_dlogp_chosen_per_token=sorted(dc)[n // 2],
             tokenweighted_dlogp_chosen_per_token=sum(a[0] - b[0] for a, b in zip(l1, l0)) / sum(nc),
             tokenweighted_dlogp_rejected_per_token=sum(a[1] - b[1] for a, b in zip(l1, l0)) / sum(nr),
             frac_chosen_up=sum(x > 0 for x in dc) / n,
             pref_k=sum((a[0] - b[0]) > (a[1] - b[1]) for a, b in zip(l1, l0)), n=n,
             pref_acc=sum((a[0] - b[0]) > (a[1] - b[1]) for a, b in zip(l1, l0)) / n, lp=l1, s=round(time.time() - t1, 1))
    res["epochs"].append(e); print(json.dumps({k: v for k, v in e.items() if k != "lp"}), flush=True)
res["wall_s"] = round(time.time() - t0, 1); json.dump(res, open(OUT, "w"), indent=1)
