"""Build a merged BrickGPT (base + LoRA) once, for when meta-llama access is not approved.
(AI-generated boilerplate, ported from midway_baseline_dpo_check.ipynb cell "Build the model once"; see AI_USE_LOG.md)

AvaLovelace/BrickGPT is a LoRA ADAPTER over meta-llama/Llama-3.2-1B-Instruct (gated). This takes the base weights
from the ungated mirror unsloth/Llama-3.2-1B-Instruct (same Llama 3.2 Community License), applies the adapter,
merges, and saves a plain model. Then pass `--model ~/brickgpt_merged` to every brickrl script.
The report must say the base came from the mirror (we did this for the midway baseline too).

Usage: uv run python scripts/make_merged.py --out ~/brickgpt_merged
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.expanduser("~/brickgpt_merged"))
ap.add_argument("--mirror", default="unsloth/Llama-3.2-1B-Instruct")
ap.add_argument("--adapter", default="AvaLovelace/BrickGPT")
args = ap.parse_args()

if os.path.exists(f"{args.out}/config.json"):
    print("already exists:", args.out)
else:
    base = AutoModelForCausalLM.from_pretrained(args.mirror, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    try:
        tok = AutoTokenizer.from_pretrained(args.adapter)
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.mirror)
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved merged model ->", args.out)
