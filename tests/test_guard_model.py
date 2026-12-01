"""GuardedBrickGPT with a scripted fake LLM (needs brickgpt installed; no model, no GPU).
(AI-generated, 2026-11-28; see AI_USE_LOG.md)"""
from collections import Counter

import pytest

pytest.importorskip("brickgpt")
from brickgpt.data import BrickStructure  # noqa: E402

from brickrl.connectivity_guard import make_guarded_class  # noqa: E402


class FakeTok:
    def apply_chat_template(self, *a, **k):
        return None


class FakeLLM:
    tokenizer = FakeTok()

    def save_state(self):
        pass

    def rollback_to_saved_state(self):
        pass


def make(mode, script, **kw):
    G = make_guarded_class()
    g = object.__new__(G)          # skip model loading
    g.__dict__.update(max_bricks=100, max_brick_rejections=50, temperature=0.6, temperature_increase=0.01,
                      max_temperature=2.0, max_regenerations=0, use_gurobi=False, llm=FakeLLM(),
                      instruction_fn=lambda c: c, guard_mode=mode, guard_max_rejections=kw.get("cap", 20),
                      guard_max_rollbacks=kw.get("max_rb", 20), guard_stats=Counter())
    it = iter(script)
    g.generate_brick = lambda prompt=None, temperature=None: next(it)
    return g


A, B, H = "2x2 (0,0,0)\n", "1x1 (0,0,1)\n", "2x2 (5,5,1)\n"        # H hangs (nothing below)
Z2, Z3 = "1x1 (0,0,2)\n", "1x1 (0,0,3)\n"
RESCUE = "2x4 (4,4,2)\n"                                              # z=2, overlaps H
GROUND_H = "2x2 (5,5,0)\n"


def test_reject_mode_rejects_killing_brick_then_accepts_rescue():
    # A,B,H,Z2 fine (H hangs at z=1, still rescuable). Z3 would make H dead -> rejected.
    # RESCUE (z=2, over H) accepted; Z3 now fine ({H,RESCUE} top=2). EOS with {H,RESCUE} ungrounded ->
    # resampled; GROUND_H (z=0 under H) grounds it; EOS accepted.
    g = make("reject", [A, B, H, Z2, Z3, RESCUE, Z3, "", GROUND_H, ""])
    bricks, rr = g._generate_structure("c")
    assert g.guard_stats["guard_dead_component"] == 1 and g.guard_stats["guard_eos"] == 1
    assert bricks.to_txt() == A + B + H + Z2 + RESCUE + Z3 + GROUND_H


def test_reject_mode_eos_resampled_until_grounded():
    g = make("reject", [A, H, "", GROUND_H, ""])
    bricks, rr = g._generate_structure("c")
    assert g.guard_stats["guard_eos"] == 1
    assert bricks.to_txt() == A + H + GROUND_H


def test_reject_mode_gives_up_at_cap():
    Z3b = "1x1 (1,1,3)\n"
    g = make("reject", [A, B, H, Z2, Z3, Z3b, "", ""], cap=1)
    bricks, rr = g._generate_structure("c")
    assert g.guard_stats["guard_dead_component"] == 1   # Z3 rejected
    assert g.guard_stats["guard_gave_up"] == 1          # Z3b also kills H, but cap reached -> accepted
    assert g.guard_stats["guard_eos"] == 1              # first EOS resampled, second accepted (cap)
    assert bricks.to_txt() == A + B + H + Z2 + Z3b


def test_rollback_mode_cuts_before_dead_component():
    g = make("rollback", [A, B, H, Z2, Z3,      # Z3 kills H -> cut to [A, B]
                          Z2, Z3, ""])           # regenerate: fine
    bricks, rr = g._generate_structure("c")
    assert g.guard_stats["guard_rollbacks"] == 1
    assert g.guard_stats["guard_bricks_cut"] == 3
    assert bricks.to_txt() == A + B + Z2 + Z3


def test_off_mode_is_upstream():
    g = make("off", [A, B, H, Z2, Z3, ""])
    bricks, rr = g._generate_structure("c")
    assert bricks.to_txt() == A + B + H + Z2 + Z3
