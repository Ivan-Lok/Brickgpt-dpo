"""Unit tests for build_pairs on HAND-BUILT fake log rows (no Gurobi, no model).
(AI-generated, 2026-11-28; Elwin to review against the proposal's rules. See AI_USE_LOG.md)"""
from collections import Counter

from brickrl.build_pairs import (build_prefix_pairs, common_prefix_len, join, to_local, to_prefix, to_seq,
                                 voxel_iou)

A, B, C, D, E, F = "2x4 (0,0,0)", "2x4 (0,0,1)", "2x2 (5,5,0)", "1x1 (9,9,5)", "2x2 (5,5,1)", "1x4 (0,0,2)"


def att(k, bricks, L, stress=None):
    return dict(attempt=k, attempt_txt=join(bricks), prefix_len=L, brick_stress=stress, first_flagged_idx=None,
                cuts=[L], stable=L is None, start_len=0, n_bricks=len(bricks))


def row(final, attempts, stable=True, gt=None):
    return dict(uid="u1", caption="a chair", final_txt=join(final), final_stable=stable, attempts=attempts,
                gt_bricks=gt)


def test_basic_triple():
    r = row([A, B, C], [att(0, [A, D, F], 1, [0, 1.0, 1.2]), att(1, [A, B, C], None)])
    d = Counter()
    (t,) = build_prefix_pairs(r, d, iou_delta=None)
    assert t["P"] == [A] and t["y_l"] == [D, F] and t["y_w"] == [B, C]
    assert t["y_l_stress"] == [1.0, 1.2]


def test_prefix_cut_by_later_rollback_dropped():
    # rollback 0 keeps P=[A,B]; rollback 1 cuts into it (P=[A]); final starts [A, C] -> P_0 invalid
    r = row([A, C], [att(0, [A, B, D], 2), att(1, [A, B, F], 1), att(2, [A, C], None)])
    d = Counter()
    ts = build_prefix_pairs(r, d, iou_delta=None)
    assert [t["attempt"] for t in ts] == [1]
    assert d["prefix_cut_by_later_rollback"] == 1


def test_unstable_final_gives_no_pairs():
    d = Counter()
    assert build_prefix_pairs(row([A, D], [att(0, [A, D], 1), att(1, [A, D], None)], stable=False), d) == []
    assert d["no_yw_final_unstable"] == 1


def test_empty_and_equal_sides_dropped():
    d = Counter()
    r = row([A], [att(0, [A, D], 1), att(1, [A], None)])          # y_w empty
    assert build_prefix_pairs(r, d, iou_delta=None) == [] and d["empty_side"] == 1


def test_iou():
    assert voxel_iou(join([A]), join([A])) == 1.0
    assert voxel_iou(join([A]), join([C])) == 0.0
    assert abs(voxel_iou(join([A]), join([A, B])) - 0.5) < 1e-9


def test_iou_filter():
    gt = join([A, B])
    # y_w goes far from gt (C,E), y_l matches gt (B) -> dropped with delta 0.05
    r = row([A, C, E], [att(0, [A, B], 1), att(1, [A, C, E], None)], gt=gt)
    d = Counter()
    assert build_prefix_pairs(r, d, iou_delta=0.05, iou_align=False) == [] and d["iou_filter_raw"] == 1


def test_local_truncation_and_eos():
    t = dict(uid="u1", caption="c", attempt=0, P=[A], y_w=[B, C, F], y_l=[D], iou_w=None, iou_l=None)
    p = to_local(t, 5)
    assert p["n_w"] == p["n_l"] == 1 and p["chosen_txt"] == join([B]) and p["rejected_txt"] == join([D])
    assert p["chosen_eos"] is False and p["rejected_eos"] is False and p["variant"] == "local_m5"
    s, q = to_seq(t), to_prefix(t)
    assert s["prefix_txt"] == "" and s["chosen_txt"] == join([A, B, C, F]) and s["chosen_eos"]
    assert q["prefix_txt"] == join([A]) and q["rejected_eos"]


def test_strip_common_prefix():
    t = dict(uid="u1", caption="c", attempt=0, P=[A], y_w=[B, C], y_l=[B, D, F], iou_w=None, iou_l=None)
    p = to_local(t, 5)
    assert p["prefix_txt"] == join([A, B]) and p["chosen_txt"] == join([C]) and p["rejected_txt"] == join([D])
    assert to_local(t, 5, strip_common=False)["prefix_txt"] == join([A])
    assert common_prefix_len([B, C], [B, C]) == 2


def test_duplicate_triple_kept_once():
    r = row([A, B], [att(0, [A, D], 1), att(1, [A, D], 1), att(2, [A, B], None)])
    d = Counter()
    assert len(build_prefix_pairs(r, d, iou_delta=None)) == 1 and d["duplicate_triple"] == 1


def test_fields_match_train_dpo():
    t = dict(uid="u1", caption="c", attempt=0, P=[A], y_w=[B], y_l=[D], iou_w=None, iou_l=None)
    need = {"pair_id", "uid", "variant", "caption", "prefix_txt", "chosen_txt", "rejected_txt", "chosen_eos",
            "rejected_eos", "n_w", "n_l", "iou_w", "iou_l"}
    for p in (to_seq(t), to_prefix(t), to_local(t, 5)):
        assert need <= set(p)


def test_empty_prefix_flag_and_drop():
    r = row([B, C], [att(0, [D, F], 0), att(1, [B, C], None)])
    (t,) = build_prefix_pairs(r, Counter(), iou_delta=None)
    assert t["prefix_empty"] and t["P"] == []
    d = Counter()
    assert build_prefix_pairs(r, d, iou_delta=None, drop_empty_prefix=True) == [] and d["empty_prefix"] == 1


def test_aligned_iou_ignores_translation():
    shape = [A, B, "2x2 (0,4,0)"]
    shifted = ["2x4 (7,9,0)", "2x4 (7,9,1)", "2x2 (7,13,0)"]
    assert voxel_iou(join(shape), join(shifted)) == 0.0
    assert voxel_iou(join(shape), join(shifted), align=True) == 1.0
    assert abs(voxel_iou(join([A]), join([A, B]), align=True) - 0.5) < 1e-9


def test_aligned_filter_keeps_shifted_correct_shape():
    gt = join([A, B])
    # chosen = gt shape shifted by (5,5); rejected = 1 brick exactly on gt -> raw drops it, aligned keeps it
    r = row([C, E], [att(0, [A, D], 0), att(1, [C, E], None)], gt=gt)
    d = Counter()
    assert len(build_prefix_pairs(r, d, iou_delta=0.05, iou_align=True)) == 1
    assert d["iou_would_drop_raw"] == 1


def test_long_builds_not_dropped_by_default():
    long_w = [f"1x1 ({i % 20},{i // 20},0)" for i in range(400)]   # ~4150 est. tokens > old 3500 cap
    r = row(long_w, [att(0, ["1x1 (0,0,0)", D], 1), att(1, long_w, None)])
    assert len(build_prefix_pairs(r, Counter(), iou_delta=None)) == 1
    assert build_prefix_pairs(r, Counter(), iou_delta=None, max_tokens=3500) == []
