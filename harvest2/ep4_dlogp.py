"""ep4 vs ep2 Δlogp calibration (AI-generated, Claude cloud Controller, 2026-12-01; Fable request).
Forward pass only. On ep4's own prefix-DPO training pairs (runs/guard_harvest/mix_prefix_only/train_mix.jsonl):
summed completion logp of chosen and rejected under ep4 (policy) and ep2 (= reference here), with train_dpo's own
tokenization (prompt via chat template, completion + EOS iff *_eos). Reports mean Δlogp per continuation token
(Δ summed over tokens / n tokens, then averaged over pairs) and token-weighted, plus per brick."""
import json, sys, time
import torch
from brickrl.train_dpo import load_sft, make_tokenize_fn

EP4, EP2, PAIRS, OUT = sys.argv[1:5]

@torch.no_grad()
def lps(model, toks, dev):
    out = []
    for t in toks:
        r = []
        for comp in (t["chosen_ids"], t["rejected_ids"]):
            ids = torch.tensor([t["prompt_ids"] + comp], device=dev)
            lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
            tl = lp.gather(1, ids[0, 1:][:, None])[:, 0][len(t["prompt_ids"]) - 1:]
            r.append(float(tl.sum()))
        out.append(r)
    return out

t0 = time.time(); dev = "cuda"
pairs = [json.loads(l) for l in open(PAIRS) if l.strip()]
m2, tok = load_sft(EP2); m2.to(dev).eval()
fn = make_tokenize_fn(tok); toks = [fn(p) for p in pairs]
l2 = lps(m2, toks, dev); del m2; torch.cuda.empty_cache()
m4, _ = load_sft(EP4); m4.to(dev).eval()
l4 = lps(m4, toks, dev); del m4
rows = []
for p, t, (c2, r2), (c4, r4) in zip(pairs, toks, l2, l4):
    nc, nr = len(t["chosen_ids"]), len(t["rejected_ids"])
    rows.append(dict(pair_id=p.get("pair_id"), n_tok_chosen=nc, n_tok_rejected=nr, n_w=p.get("n_w"), n_l=p.get("n_l"),
                     lp_ep2_chosen=c2, lp_ep4_chosen=c4, lp_ep2_rejected=r2, lp_ep4_rejected=r4,
                     dlogp_chosen_per_tok=(c4 - c2) / max(1, nc), dlogp_rejected_per_tok=(r4 - r2) / max(1, nr),
                     dlogp_chosen_per_brick=(c4 - c2) / max(1, p.get("n_w") or 1),
                     dlogp_rejected_per_brick=(r4 - r2) / max(1, p.get("n_l") or 1)))
n = len(rows); mean = lambda k: sum(r[k] for r in rows) / n
srt = lambda k: sorted(r[k] for r in rows)
summ = dict(
    n_pairs=n, policy=EP4, reference=EP2, pairs=PAIRS,
    mean_dlogp_chosen_per_token=mean("dlogp_chosen_per_tok"),
    mean_dlogp_rejected_per_token=mean("dlogp_rejected_per_tok"),
    median_dlogp_chosen_per_token=srt("dlogp_chosen_per_tok")[n // 2],
    tokenweighted_dlogp_chosen_per_token=sum(r["lp_ep4_chosen"] - r["lp_ep2_chosen"] for r in rows) / sum(r["n_tok_chosen"] for r in rows),
    tokenweighted_dlogp_rejected_per_token=sum(r["lp_ep4_rejected"] - r["lp_ep2_rejected"] for r in rows) / sum(r["n_tok_rejected"] for r in rows),
    mean_dlogp_chosen_per_brick=mean("dlogp_chosen_per_brick"), mean_dlogp_rejected_per_brick=mean("dlogp_rejected_per_brick"),
    frac_chosen_up=sum(r["dlogp_chosen_per_tok"] > 0 for r in rows) / n,
    mean_tok_chosen=mean("n_tok_chosen"), mean_tok_rejected=mean("n_tok_rejected"),
    note="ep4 = SFT + 4 epochs prefix-DPO on these 284 pairs; ep2 = runs/final/models/prefix (SFT + 2 epochs). Δ = ep4 - ep2. Tokens include EOS when *_eos.",
    wall_s=round(time.time() - t0, 1))
json.dump(dict(summary=summ, rows=rows), open(OUT, "w"), indent=1)
print(json.dumps(summ, indent=1))
