# Strict guard (Ivan's idea, 2026-11-30) — NOT launched

Rule: every brick at z>0 must overlap a brick of a GROUNDED component at z-1 when placed (reject + resample, cap 20/brick,
then guard_gave_up accepts it). Current `reject` guard is the lenient version: a hanging brick is allowed while layer z+1
can still tie it in; it only rejects at z+2 (component dead).

GT check (250 eval GT builds, data/eval_dataset.json): strict rule would reject 3,146/29,881 GT bricks (10.5%);
225/250 GT builds contain bricks hanging at placement time. So strict = 100% connectivity but forbids GT-style overhangs.

## Apply (box, project root; src/ untouched)
    python3 strict_guard/apply_strict.py src src_strict
Tested on both known src versions (frozen harvest copy and Mac copy with feedback mode): edits assert, py_compile ok.

## Pilot (42 prompts, resumable to 131 with EVAL_N=131)
    K=3 EVAL_N=42 bash runs/guard_harvest/scripts/geval.sh sft_strictguard <SFT merged dir> strict $HOME/brickgpt-project/src_strict
    K=3 EVAL_N=42 bash runs/guard_harvest/scripts/geval.sh ep4_strictguard runs/guard_harvest/models/prefix_ep4 strict $HOME/brickgpt-project/src_strict
<SFT merged dir> must contain model.safetensors (geval checks); SFT = AvaLovelace/BrickGPT, e.g. its HF snapshot dir under ~/hf_cache/hub/.
