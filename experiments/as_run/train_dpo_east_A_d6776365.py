"""DPO (seq / prefix / local) on a fresh LoRA over BrickGPT, pi_ref = pi_SFT.
(AI-generated boilerplate; see AI_USE_LOG.md)

Usage (pilot):
  python -m brickrl.train_dpo --pairs data/pairs_local_m5.jsonl --out runs/dpo_local_m5_pilot \
      --beta 0.1 --epochs 1 --lr 5e-6
Output: runs/<name>/ holds a LoRA adapter over the merged BrickGPT weights. Load for eval with
  BrickGPTConfig(model_name_or_path="runs/<name>/merged")   (merged copy saved at the end)

Why tokenization is done here and not by TRL: BrickGPT continues a partial build with
apply_chat_template(..., continue_final_message=True), and TRL's default path would add a
generation prompt / force an EOS on every completion. We build prompt_ids / chosen_ids /
rejected_ids ourselves so training context == inference context, and so DPO-local
completions can end WITHOUT EOS (see build_pairs.py).
"""
import argparse

import torch
from datasets import Dataset
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from brickgpt.models.brickgpt import create_instruction

from .io_utils import read_jsonl

BASE = "AvaLovelace/BrickGPT"


def pick_precision():
    """bf16 on Ampere+ (A10G, compute capability >= 8). T4 (sm75): plain fp32, because TRL's chunked-logprob
    kernel does half->fp32 GEMMs that need sm80 (and torch reports bf16 "supported" on T4 via emulation)."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, dict(bf16=True, fp16=False)
    if torch.cuda.is_available():
        return torch.float32, dict(bf16=False, fp16=False)
    return torch.float32, dict(bf16=False, fp16=False)   # CPU (tests only)


def load_sft(model_id: str, dtype=torch.bfloat16):
    """pi_SFT as a plain (merged) model. If the repo is a LoRA adapter (adapter_config.json),
    merge it; then our new LoRA sits on top, and with peft_config + ref_model=None TRL uses
    adapters-off = pi_SFT as pi_ref. UNVERIFIED which form AvaLovelace/BrickGPT ships: the
    print below tells you on first run."""
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoPeftModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model = model.merge_and_unload()
        print(f"{model_id}: LoRA adapter found, merged into base")
    except (ValueError, OSError):
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        print(f"{model_id}: full model (no adapter)")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _ids(x):
    """apply_chat_template returns list[int] (transformers 4.x) or a BatchEncoding (5.x)."""
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    return list(x)


def make_tokenize_fn(tok):
    eos = [tok.eos_token_id]

    def fn(ex):
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": create_instruction(ex["caption"])}]
        if ex["prefix_txt"]:
            msgs.append({"role": "assistant", "content": ex["prefix_txt"]})
            prompt_ids = _ids(tok.apply_chat_template(msgs, continue_final_message=True))
        else:
            prompt_ids = _ids(tok.apply_chat_template(msgs, add_generation_prompt=True))
        c = tok(ex["chosen_txt"], add_special_tokens=False)["input_ids"] + (eos if ex["chosen_eos"] else [])
        r = tok(ex["rejected_txt"], add_special_tokens=False)["input_ids"] + (eos if ex["rejected_eos"] else [])
        return {"prompt_ids": prompt_ids, "chosen_ids": c, "rejected_ids": r}

    return fn


class BrickDPOTrainer(DPOTrainer):
    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        cols = dataset.column_names
        return dataset.map(make_tokenize_fn(processing_class), remove_columns=cols,
                           desc=f"Tokenizing {dataset_name} (BrickGPT format)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=6144)  # long builds: ~10 tokens/brick; == build_pairs --max_tokens
    ap.add_argument("--limit", type=int, default=None, help="use first N pairs (matched budgets: 500/1k/2k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=-1, help="for pipeline checks")
    ap.add_argument("--no_merge", action="store_true", help="skip saving a merged copy")
    ap.add_argument("--eval_pairs", "--eval_file", dest="eval_pairs", default=None,
                    help="held-out pairs (same jsonl format): evaluated after every epoch and once more at the end "
                         "-> <out>/eval_metrics.json (Gate 3: eval_rewards/accuracies, eval_loss, ...)")
    ap.add_argument("--rpo_alpha", type=float, default=None,
                    help="RPO: add rpo_alpha * NLL on the chosen tokens to the DPO loss (default: off, plain DPO)")
    ap.add_argument("--precompute_ref_log_probs", action="store_true",
                    help="TRL: compute the reference log-probs once before training instead of every step "
                         "(2026-11-29; checked against the on-the-fly values by runs/guard_harvest/scripts/verify_precompute.py)")
    args = ap.parse_args()

    rows = list(read_jsonl(args.pairs))[: args.limit]
    keep = ["caption", "prefix_txt", "chosen_txt", "rejected_txt", "chosen_eos", "rejected_eos"]
    ds = Dataset.from_list([{k: r[k] for k in keep} for r in rows])
    print(f"{len(ds)} pairs from {args.pairs}")
    eval_ds = None
    if args.eval_pairs:
        eval_ds = Dataset.from_list([{k: r[k] for k in keep} for r in read_jsonl(args.eval_pairs)])
        print(f"{len(eval_ds)} eval pairs from {args.eval_pairs}")

    dtype, prec = pick_precision()
    model, tok = load_sft(args.model, dtype)
    peft_cfg = LoraConfig(r=32, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                          lora_dropout=0.05, task_type="CAUSAL_LM")   # same config as BrickGPT
    # --rpo_alpha (2026-11-29): RPO-style DPO + alpha * NLL on the chosen completion tokens. TRL 1.18 has no rpo_alpha
    # field; the same loss is loss_type ["sigmoid", "sft"] with weights [1, alpha] ("sft" = mean chosen-token NLL).
    # Default None -> plain DPO, unchanged.
    loss_kw = (dict(loss_type=["sigmoid", "sft"], loss_weights=[1.0, args.rpo_alpha]) if args.rpo_alpha else {})
    cfg = DPOConfig(
        output_dir=args.out, beta=args.beta, learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length, gradient_checkpointing=True, max_steps=args.max_steps, **prec,
        logging_steps=5, save_strategy="epoch", report_to="none", seed=args.seed,
        eval_strategy="epoch" if eval_ds is not None else "no", per_device_eval_batch_size=args.bs, **loss_kw,
        **(dict(precompute_ref_log_probs=True) if args.precompute_ref_log_probs else {}),
    )
    trainer = BrickDPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=ds, eval_dataset=eval_ds,
                              processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(args.out)
    import json
    if eval_ds is not None:
        with open(f"{args.out}/eval_metrics.json", "w") as f:
            json.dump(trainer.evaluate(), f, indent=1)
    with open(f"{args.out}/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    if args.no_merge:
        return
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{args.out}/merged")
    tok.save_pretrained(f"{args.out}/merged")
    print(f"saved adapter -> {args.out}, merged model -> {args.out}/merged")


if __name__ == "__main__":
    main()
