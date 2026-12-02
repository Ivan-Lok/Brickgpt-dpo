"""Gurobi stability with an explicit residual tolerance + raw per-brick residuals.
(AI-generated, 2026-11-28; see AI_USE_LOG.md)

Why: upstream brickgpt.stability_analysis.stability_score marks a brick score 1 ("unstable") when ANY
force/torque equilibrium residual is > 0 strictly. On EC2 most such residuals were float noise
(1e-22..1e-14 N) from an OPTIMAL solve, so "first unstable brick" became index 0 -> P = empty.

How: we take upstream's own source at import time (pinned brickgpt commit), keep the whole model
build + solve unchanged, and replace ONLY the final scoring block so it returns, per brick:
  residual = max(|F_x|,|F_y|,|F_z|,|tau_1|,|tau_2|)   and   min_c = min over studs of (T - f_down)
Scores at any tol are then  1 if residual > tol or min_c <= 0  else  1 - min_c / T   (per voxel)
-> tol = 0 reproduces upstream exactly (same formula, same floats). One solve serves every tol.
Bricks with brick_id 0/1/13 are skipped by upstream (score 0); we keep that.
Eval / BrickGPT upstream are NOT changed; only LoggingBrickGPT and pair_quality use this.
"""
import inspect

import numpy as np
from brickgpt.data import brick_library
from brickgpt.stability_analysis import StabilityConfig
from brickgpt.stability_analysis import stability_analysis as _sa

_ANCHOR = "    heatmap_color = np.zeros((world_dim[0], world_dim[1], world_dim[2], 3))"
_NEW_TAIL = '''    residual, min_cs = {}, {}
    for key in brick_structure.keys():
        brick = brick_structure[key]
        brick_id = str(brick["brick_id"])
        if brick_id == "0" or brick_id == "1" or brick_id == "13":
            continue
        if brick["ori"] == 0:
            h = brick_library[brick_id]["height"]
            w = brick_library[brick_id]["width"]
        else:
            w = brick_library[brick_id]["height"]
            h = brick_library[brick_id]["width"]
        brick_x = brick["x"]
        brick_y = brick["y"]
        brick_z = brick["z"]
        min_c = T_
        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                force_key = gen_key(i, j, brick_z)
                if "f_down" in force_dict[force_key]:
                    for k in range(len(force_dict[force_key]["f_down"])):
                        c = T_ - force_dict[force_key]["f_down"][k].X
                        min_c = min(c, min_c)
        b = int(key) - 1
        residual[key] = max(force_abs_sum_z[b].X, force_abs_sum_x[b].X, force_abs_sum_y[b].X,
                            torque_abs_sum_1[b].X, torque_abs_sum_2[b].X)
        min_cs[key] = min_c
    model.close()
    return dict(ok=True, residual=residual, min_c=min_cs, T=T_)
'''


def _build():
    src = inspect.getsource(_sa.stability_score)
    assert _ANCHOR in src, "upstream stability_score changed; update stability_tol.py"
    src = src.split(_ANCHOR)[0] + _NEW_TAIL
    src = src.replace("return np.ones(world_dim), model.NumVars, model.NumConstrs, total_t, solve_t",
                      "return dict(ok=False)")
    src = src.replace("def stability_score(", "def stability_raw(")
    ns = dict(vars(_sa))
    exec(compile(src, "<brickrl.stability_tol>", "exec"), ns)
    return ns["stability_raw"]


stability_raw = _build()


def raw_solve(bricks) -> dict:
    """bricks: brickgpt.data.BrickStructure (no collisions / out-of-bounds, like upstream requires)."""
    return stability_raw(bricks.to_json(), brick_library, StabilityConfig(world_dimension=(bricks.world_dim,) * 3))


def scores_at_tol(bricks, raw: dict, tol: float = 0.0) -> np.ndarray:
    """Voxel score grid identical to upstream stability_scores() when tol == 0."""
    wd = (bricks.world_dim,) * 3
    if not raw["ok"]:
        return np.ones(wd)
    out = np.zeros(wd)
    T = raw["T"]
    for idx, b in enumerate(bricks.bricks):
        key = str(idx + 1)
        if key not in raw["residual"]:
            continue
        r, mc = raw["residual"][key], raw["min_c"][key]
        out[b.slice] = 1 if (r > tol or mc <= 0) else 1 - mc / T
    return out


def per_brick_raw(bricks, raw: dict) -> tuple[list | None, list | None]:
    """(residual per brick, min_c/T per brick); None entries for skipped brick ids."""
    if not raw["ok"]:
        return None, None
    res = [raw["residual"].get(str(i + 1)) for i in range(len(bricks))]
    mc = [None if raw["min_c"].get(str(i + 1)) is None else raw["min_c"][str(i + 1)] / raw["T"]
          for i in range(len(bricks))]
    return res, mc
