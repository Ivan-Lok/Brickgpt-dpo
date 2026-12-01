"""Connectivity guard: catch floating / ungrounded bricks DURING generation instead of after.
(AI-generated, 2026-11-28, Ivan asked for it; CPU-tested only. See AI_USE_LOG.md)

Why not "reject any brick with nothing below it": in the 250 eval GT builds, 225 builds (9% of bricks)
have bricks with nothing directly below; they hang from a brick placed in the layer ABOVE later.
LEGO bricks only connect vertically (stud overlap between z and z+1), and BrickGPT outputs (and the
GT data) are sorted by z ascending (250/250 GT builds). So a brick at layer z can still be rescued by a
later brick at z+1, but once generation reaches layer z+2 nothing can touch layer z any more.

Rule (exact under z-sorted generation): after adding a brick at height z_ref, a connected component
that does not touch the ground (z=0) is DEAD iff its top layer <= z_ref - 2. At EOS, every ungrounded
component is dead. Covers both BrickGPT failure types we see in rollbacks: has_floating_bricks()
(an isolated brick = singleton component) and ungrounded components (connectivity_score == 1).
It does NOT cover load-bearing physics (Gurobi), which stays with the normal rollback.

Confirmed in BrickGPT @9c53c7c (models/brickgpt.py, _try_adding_brick): upstream rejection sampling
only checks ill_formatted / not_in_library / out_of_bounds / collision. No connectivity check.

Two modes (GuardedBrickGPT, --guard_mode):
  reject   : the brick that would make a NEW component dead is rejected inside BrickGPT's own rejection
             sampling (reason 'guard_dead_component'); the model resamples, e.g. a z+1 brick that
             rescues it. EOS is resampled too while an ungrounded component can still be rescued
             (top >= z_last - 1; 'guard_eos', capped at --guard_max_rejections per CAPTION so the guard
             cannot force ever-longer builds). After --guard_max_rejections dead-component rejections for
             one brick the guard gives up and accepts it ('guard_gave_up'); that component is then not
             tested again (fix 2026-11-29: before, every later brick was rejected 20x for it).
  rollback : "stop immediately": as soon as a component dies, cut the build before the first brick
             of the dead component (like upstream's cut, but earlier and without Gurobi) and
             regenerate from there; at most --guard_max_rollbacks per caption, separate from
             max_regenerations. The usual Gurobi rollback still runs on the finished build.
If the model ever emits a brick lower than an earlier one, z_ref is that brick's z, i.e. the rule
gets more lenient, never stricter.
"""
from collections import Counter

GROUND = -1


# ---------------- pure python core (no brickgpt / torch import; unit-tested) ----------------

def parse(txt_or_lines) -> list[tuple[int, int, int, int, int]]:
    """'hxw (x,y,z)' lines -> [(h, w, x, y, z)]. Accepts a string or a list of lines/tuples."""
    if isinstance(txt_or_lines, str):
        txt_or_lines = txt_or_lines.split("\n")
    out = []
    for ln in txt_or_lines:
        if isinstance(ln, tuple):
            out.append(ln)
            continue
        ln = ln.strip()
        if not ln:
            continue
        dims, pos = ln.split(" ", 1)
        h, w = map(int, dims.split("x"))
        x, y, z = map(int, pos.strip("()").split(","))
        out.append((h, w, x, y, z))
    return out


def _overlap(a, b) -> bool:
    ha, wa, xa, ya, _ = a
    hb, wb, xb, yb, _ = b
    return xa < xb + hb and xa + ha > xb and ya < yb + wb and ya + wa > yb


def components(bricks) -> list[dict]:
    """Connected components under BrickGPT's rule (stud overlap between z and z+1; z=0 touches ground).
    Returns [{'idx': sorted brick indices, 'grounded': bool, 'top': max z, 'first': min index}]."""
    b = parse(bricks)
    parent = list(range(len(b)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_z: dict[int, list[int]] = {}
    for i, br in enumerate(b):
        by_z.setdefault(br[4], []).append(i)
    for z, ids in by_z.items():
        for i in ids:
            for j in by_z.get(z + 1, []):
                if _overlap(b[i], b[j]):
                    parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(b)):
        groups.setdefault(find(i), []).append(i)
    return [dict(idx=ids, grounded=any(b[i][4] == 0 for i in ids), top=max(b[i][4] for i in ids), first=min(ids))
            for ids in groups.values()]


def dead_components(bricks, z_ref: int | None = None, at_eos: bool = False) -> list[dict]:
    """Ungrounded components that no future brick can reach. z_ref = z of the newest brick
    (default: last brick). at_eos=True: every ungrounded component is dead."""
    b = parse(bricks)
    if not b:
        return []
    if z_ref is None:
        z_ref = b[-1][4]
    return [c for c in components(b) if not c["grounded"] and (at_eos or c["top"] <= z_ref - 2)]


def would_kill(bricks, new_brick) -> bool:
    """True if appending new_brick makes a component dead that was not dead before it (the reject-mode test).
    before = dead set of the existing bricks (z_ref = z of their last brick; empty if there are none), after = dead
    set with new_brick (z_ref = its z). Dead components are frozen (no later brick can touch them), so they are
    compared by frozenset(idx), and a component the guard already gave up on is not tested again (fix 2026-11-29)."""
    old = parse(bricks)
    b = old + parse([new_brick])
    before = {frozenset(c["idx"]) for c in dead_components(old)}
    return any(frozenset(c["idx"]) not in before for c in dead_components(b, z_ref=b[-1][4]))


def guard_cut(bricks, at_eos: bool = False) -> int:
    """Rollback-mode cut: length of the longest prefix with no dead component (cut before the first
    brick of the earliest dead component, repeat, because cutting can un-ground a hanging brick).
    at_eos=True for a build that ended: the first cut treats every ungrounded component as dead."""
    b = parse(bricks)
    n = len(b)
    first = True
    while n > 0:
        dead = dead_components(b[:n], z_ref=b[n - 1][4], at_eos=at_eos and first)
        first = False
        if not dead:
            return n
        n = min(c["first"] for c in dead)
    return 0


def failure_type(bricks) -> str:
    """'floating' if the FINISHED build has an ungrounded component or a brick with nothing above/below
    (BrickGPT has_floating_bricks); else 'connected'. Physics vs stable needs Gurobi (classify_failures)."""
    return "floating" if dead_components(bricks, at_eos=True) else "connected"


# ---------------- BrickGPT subclass (needs brickgpt + torch; import lazily) ----------------

def make_guarded_class(base=None):
    """base: BrickGPT (eval) or brickrl.rollback_logger.LoggingBrickGPT (harvest)."""
    from brickgpt.data import Brick, BrickStructure
    if base is None:
        from brickgpt.models import BrickGPT as base

    def as_tuple(br):
        return (br.h, br.w, br.x, br.y, br.z)

    class GuardedBrickGPT(base):
        def __init__(self, cfg, *args, guard_mode: str = "reject", guard_max_rejections: int = 20,
                     guard_max_rollbacks: int = 20, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            assert guard_mode in ("reject", "rollback", "off")
            self.guard_mode = guard_mode
            self.guard_max_rejections = guard_max_rejections
            self.guard_max_rollbacks = guard_max_rollbacks
            self.guard_stats = Counter()     # per __call__; returned in the result dict

        # ---- reject mode: copy of upstream generate_brick_with_rejection_sampling + 2 guard checks ----
        def generate_brick_with_rejection_sampling(self, prompt=None, bricks=BrickStructure([])):
            if self.guard_mode != "reject":
                return super().generate_brick_with_rejection_sampling(prompt, bricks)
            rejection_reasons, rejected_bricks = Counter(), set()
            existing = [as_tuple(br) for br in bricks.bricks]
            n_guard = 0
            brick, temperature = "", self.temperature
            for generation_num in range(self.max_brick_rejections + 1):
                self.llm.save_state()
                brick = self.generate_brick(prompt, temperature=temperature)
                if not brick:   # EOS
                    # EOS cap is per caption (not per brick): rejecting EOS forever would just make builds longer.
                    # Only reject while some ungrounded component can still be rescued (top >= z_last - 1).
                    n_eos = self.guard_stats["guard_eos"] + rejection_reasons["guard_eos"]
                    if (n_eos < self.guard_max_rejections and existing
                            and any(not c["grounded"] and c["top"] >= existing[-1][4] - 1
                                    for c in components(existing))):
                        self.llm.rollback_to_saved_state()
                        rejection_reasons.update(["guard_eos"])
                        continue
                    break
                if self.max_brick_rejections == 0:
                    break
                result = self._try_adding_brick(brick, bricks, rejected_bricks)
                if result == "success" and would_kill(existing, as_tuple(Brick.from_txt(brick))):
                    if n_guard < self.guard_max_rejections:
                        result = "guard_dead_component"
                        n_guard += 1
                    else:
                        rejection_reasons.update(["guard_gave_up"])   # accepted anyway
                if result == "success":
                    break
                if generation_num == self.max_brick_rejections:
                    break
                self.llm.rollback_to_saved_state()
                rejection_reasons.update([result])
                rejected_bricks.add(brick)
                if result == "already_rejected":
                    temperature = min(self.max_temperature, temperature + self.temperature_increase)
            self.guard_stats.update(k for k in rejection_reasons.elements() if k.startswith("guard_"))
            return brick, rejection_reasons

        # ---- rollback mode: stop the structure as soon as a component dies ----
        def _generate_structure(self, caption, starting_bricks=BrickStructure([])):
            if self.guard_mode != "rollback":
                return super()._generate_structure(caption, starting_bricks)
            import copy
            bricks = copy.deepcopy(starting_bricks)
            rejection_reasons = Counter()
            for _ in range(self.guard_max_rollbacks + 1):
                bricks, rr, died = self._generate_until_dead(caption, bricks)
                rejection_reasons.update(rr)
                if not died or self.guard_stats["guard_rollbacks"] >= self.guard_max_rollbacks:
                    break
                n = guard_cut([as_tuple(br) for br in bricks.bricks], at_eos=(died == "eos"))
                self.guard_stats["guard_rollbacks"] += 1
                self.guard_stats["guard_bricks_cut"] += len(bricks) - n
                bricks = BrickStructure(bricks.bricks[:n])
            return bricks, rejection_reasons

        def _generate_until_dead(self, caption, bricks):
            """Upstream _generate_structure loop, but returns (bricks, reasons, died) at the first dead
            component (died=True, or "eos" if the build ended with an ungrounded component)."""
            txt = bricks.to_txt()
            messages = [{"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": self.instruction_fn(caption)}]
            if txt:
                messages.append({"role": "assistant", "content": txt})
                prompt = self.llm.tokenizer.apply_chat_template(messages, continue_final_message=True,
                                                                return_tensors="pt")
            else:
                prompt = self.llm.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                                return_tensors="pt")
            reasons = Counter()
            tuples = [as_tuple(br) for br in bricks.bricks]
            for brick_num in range(self.max_bricks - len(bricks)):
                brick, rr = self.generate_brick_with_rejection_sampling(prompt if brick_num == 0 else None,
                                                                        bricks=bricks)
                if not brick:
                    return bricks, reasons, ("eos" if tuples and dead_components(tuples, at_eos=True) else False)
                reasons.update(rr)
                b = Brick.from_txt(brick)
                bricks.add_brick(b)
                tuples.append(as_tuple(b))
                if dead_components(tuples, z_ref=b.z):
                    return bricks, reasons, True
            return bricks, reasons, False

        def __call__(self, caption):
            self.guard_stats = Counter()
            out = super().__call__(caption)
            out["guard_stats"] = dict(self.guard_stats)
            # run_baseline / rollback_logger only save rejection_reasons: store the guard stats there too
            out["rejection_reasons"] = Counter(out["rejection_reasons"]) + Counter(
                {f"stats_{k}": v for k, v in self.guard_stats.items()})
            return out

    return GuardedBrickGPT
