"""CPU dry run of the whole pipeline with a TINY RANDOM model. No GPU, no HF download, no WLS license.
(AI-generated test harness; see AI_USE_LOG.md)

What it proves before you pay for EC2:
  1. the env imports (brickgpt + transformers + trl + peft + datasets + gurobipy) and versions agree
  2. BrickGPT decoding runs end-to-end on our tokenizer setup (RS on, RB on -> rollbacks fire)
  3. Gurobi stability check runs (pip's size-limited license is enough for tiny builds)
  4. train_dpo.py's prompt tokens == the prompt BrickGPT builds at inference (training context == inference context)
  5. train_dpo.py trains + saves + merges for seq / prefix / local pairs, and BrickGPT can load the merged model
It proves NOTHING about quality (the model is random).

Usage:  uv run python scripts/cpu_dryrun.py            (~3-6 min on a laptop CPU)
"""
import json
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import transformers  # noqa: E402
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from brickgpt.data import BrickStructure  # noqa: E402
from brickgpt.models import BrickGPT, BrickGPTConfig  # noqa: E402
from brickgpt.models.brickgpt import create_instruction  # noqa: E402

LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# Same structure as Llama-3.2-Instruct's template (system/user/assistant headers, content | trim), minus the date preamble.
CHAT_TEMPLATE = (
    "{{- bos_token }}{%- for message in messages %}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' }}"
    "{%- endfor %}{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}"
)
SPECIALS = ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|finetune_right_pad_id|>"]
OK = "\033[32mPASS\033[0m"


def step(msg):
    print(f"\n=== {msg}", flush=True)


def make_tiny_model(out: Path, eval_rows):
    """Byte-level BPE with Llama-3's pre-tokenizer regex, trained on real builds, + a 2-layer random Llama."""
    corpus = [r["messages"][-1]["content"] for r in eval_rows] + [create_instruction(r["caption"]) for r in eval_rows]
    corpus += ["You are a helpful assistant."] * 50
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(LLAMA3_SPLIT), behavior="isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=1500, special_tokens=SPECIALS,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                                  pad_token="<|finetune_right_pad_id|>")
    tok.chat_template = CHAT_TEMPLATE
    for s in [str(i) for i in range(20)] + ["x", " (", ",", ")\n"]:      # BrickGPT's logit masking needs 1 token each
        assert len(tok.tokenize(s)) == 1, f"{s!r} -> {tok.tokenize(s)}"
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():   # a random model may say EOS at once: make each brick-size token compete evenly with EOS,
        W = model.lm_head.weight   # so it emits ~10+ bricks and rollbacks fire
        for d in range(1, 9):
            i = tok.convert_tokens_to_ids(tok.tokenize(str(d))[0])
            W[i] = W[tok.eos_token_id] + 0.5 * W[i]
    model.save_pretrained(out)
    tok.save_pretrained(out)


def main():
    t_all = time.time()
    print("versions:", {m.__name__: m.__version__ for m in [torch, transformers, __import__("trl"), __import__("peft"),
                                                            __import__("datasets"), __import__("numpy")]})
    eval_rows = json.load(open(ROOT / "data" / "eval_dataset.json"))
    tmp = Path(tempfile.mkdtemp(prefix="brickrl_dryrun_"))
    tiny = tmp / "tiny"

    step("1/6 tiny tokenizer + random Llama")
    make_tiny_model(tiny, eval_rows)
    print(OK, tiny)

    step("2/6 Gurobi on hand-built 2-brick structures (pip's size-limited license; real builds need WLS)")
    import gurobipy as gp
    print("gurobi", gp.gurobi.version())
    tower = BrickStructure.from_txt("2x4 (0,0,0)\n2x4 (0,0,1)\n")
    floating = BrickStructure.from_txt("2x4 (0,0,0)\n2x4 (10,10,3)\n")
    try:
        print(f"  tower stable={tower.is_stable()} (expect True); floating stable={floating.is_stable()} (expect False)")
        assert tower.is_stable() and not floating.is_stable()
        print(OK)
    except gp.GurobiError as e:   # even 2 bricks exceed pip's 2000-var cap (the model spans the whole grid)
        print(f"  \033[33mSKIP\033[0m {e}\n  -> set GRB_LICENSE_FILE to your WLS gurobi.lic and rerun; must PASS before EC2")

    step("3/6 BrickGPT decode with tiny model: RS on + RB on (connectivity check here; Gurobi needs WLS for real builds)")
    transformers.set_seed(0)
    g = BrickGPT(BrickGPTConfig(model_name_or_path=str(tiny), device="cpu", max_bricks=25, max_regenerations=3,
                                use_gurobi=False))
    n_rb = 0
    for r in eval_rows[:5]:
        t0 = time.time()
        out = g(r["caption"])
        n_rb += out["n_regenerations"]
        print(f"  {time.time() - t0:.1f}s bricks={len(out['bricks'])} regens={out['n_regenerations']} "
              f"rejections={dict(out['rejection_reasons'])}")
    assert n_rb >= 1, "expected at least one rollback over 5 captions"
    print(OK)

    step("4/6 training prompt tokens == inference prompt tokens (no-prefix and with-prefix)")
    from brickrl.train_dpo import _ids, make_tokenize_fn
    tok = g.llm.tokenizer
    fn = make_tokenize_fn(tok)
    gt = eval_rows[0]["messages"][-1]["content"].strip().split("\n")
    prefix = "\n".join(gt[:7]) + "\n"
    for P in ["", prefix]:
        ex = dict(caption=eval_rows[0]["caption"], prefix_txt=P, chosen_txt="2x4 (0,0,0)\n", rejected_txt="2x2 (5,5,5)\n",
                  chosen_eos=True, rejected_eos=False)
        train_prompt = fn(ex)["prompt_ids"]
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": g.instruction_fn(ex["caption"])}]
        if P:   # exactly what BrickGPT._generate_structure does
            msgs.append({"role": "assistant", "content": BrickStructure.from_txt(P).to_txt()})
            infer = tok.apply_chat_template(msgs, continue_final_message=True, return_tensors="pt")
        else:
            infer = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        infer_ids = _ids(infer[0] if not hasattr(infer, "keys") else infer["input_ids"][0])
        infer_ids = [int(i) for i in infer_ids]
        assert train_prompt == infer_ids, f"MISMATCH prefix={bool(P)}\n{tok.decode(train_prompt)[-80:]!r}\n{tok.decode(infer_ids)[-80:]!r}"
        print(f"  prefix={'yes' if P else 'no '}: {len(train_prompt)} tokens identical; prompt ends with "
              f"{tok.decode(train_prompt[-4:])!r}")
    print(OK)

    step("5/6 train_dpo.py on synthetic pairs: seq / prefix / local_m5, 3 steps each, then merge")
    from brickrl import make_synthetic_pairs as msp
    from brickrl import train_dpo
    from brickrl.io_utils import write_jsonl
    rng = random.Random(0)
    rows = {"seq": [], "prefix": [], "local_m5": []}
    for i, r in enumerate(eval_rows[:16]):
        lines = [ln for ln in r["messages"][-1]["content"].strip().split("\n") if ln][:40]
        k = rng.randint(len(lines) // 3, 2 * len(lines) // 3)
        P, yw = lines[:k], lines[k:]
        yl = msp.lift(yw, 3)
        j = lambda xs: "\n".join(xs) + "\n"  # noqa: E731
        base = dict(uid=str(i), caption=r["caption"])
        rows["seq"].append(base | dict(prefix_txt="", chosen_txt=j(lines), rejected_txt=j(P + yl), chosen_eos=True, rejected_eos=True))
        rows["prefix"].append(base | dict(prefix_txt=j(P), chosen_txt=j(yw), rejected_txt=j(yl), chosen_eos=True, rejected_eos=True))
        m = min(5, len(yw), len(yl))
        rows["local_m5"].append(base | dict(prefix_txt=j(P), chosen_txt=j(yw[:m]), rejected_txt=j(yl[:m]),
                                            chosen_eos=False, rejected_eos=False))
    for name, rs in rows.items():
        pf, od = tmp / f"pairs_{name}.jsonl", tmp / f"dpo_{name}"
        write_jsonl(pf, rs)
        sys.argv = ["train_dpo", "--pairs", str(pf), "--out", str(od), "--model", str(tiny), "--bs", "2",
                    "--grad_accum", "1", "--max_steps", "3", "--lr", "1e-3", "--max_length", "1024"]
        t0 = time.time()
        train_dpo.main()
        hist = json.load(open(od / "log_history.json"))
        losses = [h["loss"] for h in hist if "loss" in h]
        print(f"  {name}: {time.time() - t0:.1f}s, logged losses={losses}, merged={(od / 'merged').exists()}")
        assert (od / "merged" / "config.json").exists()
    print(OK)

    step("6/6 BrickGPT loads the merged DPO model and decodes (what eval will do)")
    g2 = BrickGPT(BrickGPTConfig(model_name_or_path=str(tmp / "dpo_local_m5" / "merged"), device="cpu",
                                 max_bricks=15, max_regenerations=0, use_gurobi=False))
    out = g2(eval_rows[1]["caption"])
    print(f"  bricks={len(out['bricks'])} first lines: {out['bricks'].to_txt()[:60]!r}")
    print(OK)
    print(f"\nALL PASSED in {time.time() - t_all:.0f}s  (scratch dir: {tmp})")


if __name__ == "__main__":
    main()
