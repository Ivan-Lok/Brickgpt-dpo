"""Tests for connectivity_guard (pure python core) + classify_failures helpers.
(AI-generated, 2026-11-28; see AI_USE_LOG.md)"""
import json
import re
from pathlib import Path

import pytest

from brickrl.classify_failures import mcnemar_exact, paired
from brickrl.connectivity_guard import components, dead_components, guard_cut, parse, would_kill

EVAL = Path(__file__).resolve().parents[1] / "data" / "eval_dataset.json"


def gt_builds():
    if not EVAL.exists():  # data/ is not part of the code submission
        pytest.skip("needs data/eval_dataset.json (BrickGPT eval prompts, not in repo)")
    for ex in json.load(open(EVAL)):
        yield [m for m in ex["messages"] if m["role"] == "assistant"][0]["content"]


def ref_ungrounded(b):
    """Reference = upstream connectivity_analysis logic (O(N^2) pairs), re-implemented without networkx."""
    n = len(b)
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            a, c = (b[i], b[j]) if b[i][4] <= b[j][4] else (b[j], b[i])
            if a[4] == c[4] - 1 and a[2] < c[2] + c[0] and a[2] + a[0] > c[2] and a[3] < c[3] + c[1] and a[3] + a[1] > c[3]:
                adj[i].add(j); adj[j].add(i)
    seen = {i for i in range(n) if b[i][4] == 0}
    stack = list(seen)
    while stack:
        for j in adj[stack.pop()]:
            if j not in seen:
                seen.add(j); stack.append(j)
    return set(range(n)) - seen


def test_hanging_brick_is_alive_until_z_plus_2():
    A = "2x2 (0,0,0)"          # pillar
    B = "2x2 (0,0,1)"          # on pillar
    H = "2x2 (2,0,1)"          # hangs: nothing below
    C = "2x4 (0,0,2)"          # bridges B and H from above -> H rescued
    assert not would_kill([A, B], H)             # H itself at the top layer: alive
    assert not would_kill([A, B, H], C)          # C at z=2 = H.z+1: still rescuable (and rescues it)
    assert not dead_components([A, B, H, C])
    # without the bridge: once z=3 starts, H (top z=1 <= 3-2) is dead
    assert would_kill([A, B, H], "1x1 (0,0,2)") is False   # z=2 brick that does not touch H: H still alive
    assert would_kill([A, B, H, "1x1 (0,0,2)"], "1x1 (0,0,3)") is True


def test_eos_kills_any_ungrounded():
    A, H = "2x2 (0,0,0)", "2x2 (5,5,1)"
    assert not dead_components([A, H])
    assert dead_components([A, H], at_eos=True)


def test_guard_cut():
    A, B, H, X, Y = "2x2 (0,0,0)", "2x2 (0,0,1)", "2x2 (5,5,1)", "1x1 (0,0,2)", "1x1 (0,0,3)"
    assert guard_cut([A, B, H, X, Y]) == 2        # cut before H (index 2)
    assert guard_cut([A, B, H], at_eos=True) == 2
    assert guard_cut([A, B]) == 2


def test_components_match_upstream_on_gt_and_guard_never_fires_on_gt():
    n_hang = 0
    for txt in gt_builds():
        b = parse(txt)
        ug = {i for c in components(b) if not c["grounded"] for i in c["idx"]}
        assert ug == ref_ungrounded(b)
        # replay brick by brick: a valid stable design must never trip the guard
        for k in range(1, len(b)):
            assert not would_kill(b[:k], b[k]), (k, b[k])
        assert not dead_components(b, at_eos=True)
        n_hang += any(br[4] > 0 and not any(o[4] == br[4] - 1 and o[2] < br[2] + br[0] and o[2] + o[0] > br[2]
                                              and o[3] < br[3] + br[1] and o[3] + o[1] > br[3] for o in b) for br in b)
    assert n_hang > 200   # most GT builds have hanging bricks -> naive "support below" rule would be wrong


def test_guard_detects_appended_floating_brick():
    for txt in list(gt_builds())[:50]:
        b = parse(txt)
        flo = (1, 1, 19, 19, max(br[4] for br in b) + 1)   # far corner above the top layer
        assert dead_components(b + [flo], at_eos=True)
        assert would_kill(b + [flo], (1, 1, 0, 0, flo[4] + 2))   # two layers up: dead mid-generation too


def test_mcnemar_and_paired():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
    base = [dict(object_id=i, floating=i < 6) for i in range(10)]
    new = [dict(object_id=i, floating=i < 2) for i in range(10)]
    r = paired(new, base, [], gurobi=False)
    assert r["floating"]["improved"] == 4 and r["floating"]["worsened"] == 0
