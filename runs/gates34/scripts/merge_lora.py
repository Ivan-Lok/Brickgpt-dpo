"""Merge a train_dpo LoRA adapter into pi_SFT and save a full model that BrickGPT can load
(brickgpt.models.llm.LLM does AutoModelForCausalLM.from_pretrained(path)). Merged in float32, so the weights are
pi_SFT (fp32, as BrickGPT loads it) + the DPO delta, with no bf16 rounding of the base weights.
(AI-generated, 2026-11-28; see AI_USE_LOG.md.)
Usage: python merge_lora.py --adapter runs/gates34/g3_lr1e-4 --out runs/gates34/merged_best [--model AvaLovelace/BrickGPT]
"""
import argparse

import torch
from peft import PeftModel

from brickrl.train_dpo import BASE, load_sft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE)
    args = ap.parse_args()
    model, tok = load_sft(args.model, torch.float32)
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"merged {args.adapter} into {args.model} -> {args.out}")


if __name__ == "__main__":
    main()
