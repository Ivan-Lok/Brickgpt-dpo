"""Cross test (Fable/red-team gate, 2026-12-01; AI-generated, Claude). Held-out captions only.
Triple = (prompt, FD = rejected minus floating component, RD = rejected minus same number of random non-floating bricks).
For each model M in {A, A_ctrl}: implicit reward r_M(y) = logp_M(y) - logp_ref(y) (sum over completion tokens).
A 'prefers FD' if r(FD) > r(RD). Pass: A prefers FD > 60% (binomial p) and A > A_ctrl.
usage: python -m ... edit_pairs/cross_test.py --ref runs/final/models/prefix --models A=edit_pairs/runs/A/merged,A_ctrl=edit_pairs/runs/A_ctrl/merged
"""
import argparse, json, math, torch, sys
sys.path.insert(0, "src")
from transformers import AutoModelForCausalLM, AutoTokenizer
from brickrl.train_dpo import make_tokenize_fn
ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--models", required=True)
ap.add_argument("--fd", default="edit_pairs/pilot_pairs_heldout.jsonl"); ap.add_argument("--rd", default="edit_pairs/pilot_ctrl_heldout.jsonl")
ap.add_argument("--out", default="edit_pairs/runs/cross_test.json"); a = ap.parse_args()
FD = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.fd)}
RD = {json.loads(l)["sample_id"]: json.loads(l) for l in open(a.rd)}
ids = sorted(set(FD) & set(RD))
tok = AutoTokenizer.from_pretrained(a.ref); fn = make_tokenize_fn(tok)
seqs = []
for i in ids:
    f, r = FD[i], RD[i]
    e = fn(dict(caption=f["caption"], prefix_txt=f["prefix_txt"], chosen_txt=f["chosen_txt"], rejected_txt=r["chosen_txt"],
                chosen_eos=True, rejected_eos=True))
    seqs.append((i, e["prompt_ids"], e["chosen_ids"], e["rejected_ids"]))
@torch.no_grad()
def lp(model, p, c):
    x = torch.tensor([p + c], device="cuda"); out = model(x).logits.float().log_softmax(-1)
    t = x[0, len(p):]; return out[0, len(p) - 1:-1].gather(-1, t[:, None]).sum().item()
def score(path):
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    res = {i: (lp(m, p, c), lp(m, p, r)) for i, p, c, r in seqs}
    del m; torch.cuda.empty_cache(); return res
ref = score(a.ref); out = dict(n=len(ids), tok_ratio_median=sorted(len(c) / len(r) for _, _, c, r in seqs)[len(seqs) // 2])
for kv in a.models.split(","):
    name, path = kv.split("="); S = score(path)
    wins = sum((S[i][0] - ref[i][0]) > (S[i][1] - ref[i][1]) for i in ids); n = len(ids)
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n
    raw = sum(S[i][0] > S[i][1] for i in ids)
    out[name] = dict(prefers_FD=wins / n, wins=wins, binom_p_one_sided=p, raw_logp_FD_gt_RD=raw / n,
                     mean_dlogp_FD=sum(S[i][0] - ref[i][0] for i in ids) / n, mean_dlogp_RD=sum(S[i][1] - ref[i][1] for i in ids) / n)
out["ref_raw_logp_FD_gt_RD"] = sum(ref[i][0] > ref[i][1] for i in ids) / len(ids)
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
