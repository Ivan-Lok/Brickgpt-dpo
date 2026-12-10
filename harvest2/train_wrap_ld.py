"""LD-DPO wrapper (AI-generated, Claude Controller 2026-12-02; Fable 2 spec). Runs runs/gates_pilot/scripts/train_wrap.py
(itself train_dpo.main() unchanged + logging_steps=1) with ONE change: DPOConfig(ld_alpha=$LD_ALPHA). Prints the active value."""
import os, sys, runpy
import brickrl.train_dpo as T
_orig = T.DPOConfig
LD = float(os.environ.get("LD_ALPHA", "0.5"))
def _ld(*a, **k):
    k["ld_alpha"] = LD
    c = _orig(*a, **k)
    print("LD_ALPHA_ACTIVE", c.ld_alpha, "precompute_ref_log_probs", c.precompute_ref_log_probs, "seed", c.seed,
          "lr", c.learning_rate, "epochs", c.num_train_epochs, "beta", c.beta, "loss_type", c.loss_type, "loss_weights", getattr(c, "loss_weights", None), flush=True)
    return c
T.DPOConfig = _ld
_tr = T.DPOTrainer.train
from transformers import TrainerCallback
class _SaveAt(TrainerCallback):
    def __init__(self, steps): self.steps = steps
    def on_step_end(self, args, state, control, **kw):
        if state.global_step in self.steps: control.should_save = True
        return control
def _train(self, *a, **k):
    print("TRAINER_LD_ALPHA", self.ld_alpha, flush=True)
    sa = [int(x) for x in os.environ.get("SAVE_AT", "").split(",") if x.strip()]
    if sa: self.add_callback(_SaveAt(set(sa))); print("SAVE_AT", sa, flush=True)
    return _tr(self, *a, **k)
T.DPOTrainer.train = _train
sys.argv = ["runs/gates_pilot/scripts/train_wrap.py"] + sys.argv[1:]
runpy.run_path("runs/gates_pilot/scripts/train_wrap.py", run_name="__main__")
