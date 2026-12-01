"""Regression tests for the 2026-11-29 reject-mode fix in connectivity_guard (AI-generated; see AI_USE_LOG.md).
Before the fix, would_kill() re-tested components that were already dead, so after one give-up every later brick was
rejected guard_max_rejections times. Now only a NEW dead component (compared by frozenset(idx)) counts, and EOS is
resampled only while an ungrounded component can still be rescued (top >= z_last - 1)."""
from collections import Counter

import pytest

from brickrl.connectivity_guard import dead_components, would_kill

A = (2, 4, 0, 0, 0)          # grounded tower base (h, w, x, y, z)
F = (2, 2, 10, 10, 1)        # ungrounded brick far away at z=1


def tower(z):
    return (2, 4, 0, 0, z)


def test_after_a_component_dies_later_bricks_are_not_rejected():
    build = [A, F, tower(1), tower(2)]
    assert would_kill(build, tower(3))                 # z=3 makes F dead (top 1 <= 3 - 2): rejected
    build.append(tower(3))                             # the guard gave up and accepted it: F is dead for good
    assert [c["idx"] for c in dead_components(build)] == [[1]]
    assert not would_kill(build, tower(4))             # F was already dead: later bricks are not rejected
    assert not would_kill(build, (1, 1, 5, 5, 3))      # nor another (ungrounded) brick at the same height


def test_a_brick_that_kills_a_fresh_component_is_still_rejected():
    assert not would_kill([], A)
    G = (2, 2, 10, 10, 4)                              # a second ungrounded brick at z=4, next to the dead F
    build = [A, F, tower(1), tower(2), tower(3), tower(4), G]
    assert not would_kill(build, tower(5))             # G (top 4) can still be rescued at z=5
    build.append(tower(5))
    assert would_kill(build, tower(6))                 # z=6 makes G dead (4 <= 6 - 2): a NEW dead component


def test_model_no_repeat_penalty_and_no_eos_resample_for_dead_only():
    """GuardedBrickGPT with a scripted fake LLM: after the give-up, the next brick is accepted at once and EOS is not
    resampled, because the only ungrounded component (H) is already dead. (The old code rejected Z4 and the EOS.)"""
    pytest.importorskip("brickgpt")
    from test_guard_model import make

    A_, B_, H_, Z2, Z3 = "2x2 (0,0,0)\n", "1x1 (0,0,1)\n", "2x2 (5,5,1)\n", "1x1 (0,0,2)\n", "1x1 (0,0,3)\n"
    Z3g, Z4 = "2x2 (0,0,3)\n", "1x1 (0,0,4)\n"      # both grounded (on Z2 / on Z3g)
    g = make("reject", [A_, B_, H_, Z2, Z3, Z3g, Z4, ""], cap=1)
    bricks, rr = g._generate_structure("c")
    assert g.guard_stats == Counter(guard_dead_component=1, guard_gave_up=1)   # no guard_eos
    assert bricks.to_txt() == A_ + B_ + H_ + Z2 + Z3g + Z4
