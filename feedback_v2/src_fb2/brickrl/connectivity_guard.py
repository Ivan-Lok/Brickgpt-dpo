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

Event log v2 (2026-11-29, reject mode, "harvest once"). Enable it with GuardedBrickGPT(..., log_events=path) /
enable_event_log(path, static), run_guarded --log_events, or brickrl.guard_harvest. One JSON line per record:
  caption_begin : caption, meta (uid, seed, worker, ...), config (sampling + guard caps), static (model / code hashes)
  step          : one per brick slot. step, prefix_bricks, every sampled candidate (brick or "" = EOS, reason, outcome,
                  temperature, lp_s / lp_m token-logprob sums, ntok, rescuable for EOS), accepted, gave_up, forced, dt
  caption_end   : final output, components, floating bricks, rescuable at end, guard_stats, rejection_reasons, dt
It is off by default and never changes outputs. scripts/build_guard_pairs.py turns the logs into DPO pairs.
"""
import hashlib
import json
import time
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


def new_dead(bricks, new_brick) -> list[dict]:
    """The components that appending new_brick makes dead and that were not dead before it.
    before = the dead set of the existing bricks (z_ref = z of their last brick; empty if there are none).
    after  = the dead set with new_brick (z_ref = its z).
    Dead components are frozen (no later brick can touch them), so they are compared by frozenset(idx)."""
    old = parse(bricks)
    b = old + parse([new_brick])
    before = {frozenset(c["idx"]) for c in dead_components(old)}
    return [c for c in dead_components(b, z_ref=b[-1][4]) if frozenset(c["idx"]) not in before]


def would_kill(bricks, new_brick) -> bool:
    """True if appending new_brick makes a NEW component dead (the reject-mode test). A component the guard already
    gave up on is not tested again (fix 2026-11-29)."""
    return bool(new_dead(bricks, new_brick))


# feedback mode (2026-11-29): text put into the model's CONTEXT only (never into the structure). The lines start with
# "#", so they can never be read as a brick line.
# feedback mode v2 (2026-11-30, AI-generated): diag_sft_feedback showed the v1 context ("<rejected brick line>\n# note")
# makes the model read rejected bricks as PLACED (next try at z >= rejected z 96%, +4.4 layers, gave up 66%, 88 floating/build).
# v2: (1) the rejected brick lives INSIDE the "#" comment, never as a brick line; (2) notes are ephemeral: after each
# rejection the context is rebuilt as clean prefix + ONLY the latest note (FB_KEEP=1); (3) after FB_MAX_NOTES brick notes
# in one step, the context goes back to clean bricks and the step continues as plain reject-mode resampling.
FB_BRICK = "# rejected {b}: the part at z={t} would be left floating, support it first\n"
FB_EOS = "# not done: the part at z={t} is floating, add a support brick\n"            # after a rejected EOS
FB_MAX_NOTES = 3


def feedback_text(rejected_brick: str, top: int) -> str:
    return FB_BRICK.format(b=rejected_brick.strip(), t=top) if rejected_brick else FB_EOS.format(t=top)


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
                     guard_max_rollbacks: int = 20, log_events: str | None = None, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            assert guard_mode in ("reject", "rollback", "off", "feedback")
            self.guard_mode = guard_mode
            self.guard_max_rejections = guard_max_rejections
            self.guard_max_rollbacks = guard_max_rollbacks
            self.guard_stats = Counter()     # per __call__; returned in the result dict
            self.enable_event_log(log_events)

        # ---- optional event log v2 (2026-11-29, "harvest once"; off by default). It only writes, and only reads
        # values that generation computes anyway: it never changes the control flow, the sampling or the returned
        # values, so outputs are identical with it on or off (tests/test_guard_events.py). ----
        def enable_event_log(self, path: str | None, static: dict | None = None):
            """path: JSONL file to append to (one per process). static: run-level info (model / code hashes, host, ...)
            copied into every caption_begin. Records (reject mode): caption_begin, step (one per brick slot, with
            every sampled candidate), caption_end. Set self._ev_meta (uid, seed, ...) before each call."""
            self._ev = open(path, "a", buffering=1) if path else None
            self._ev_static, self._ev_meta = dict(static or {}), {}
            self._ev_call, self._ev_attempt, self._ev_caption_id, self._ev_cand_lp = 0, -1, None, None

        def _log(self, event, **rec):
            self._ev.write(json.dumps(dict(v=2, event=event, caption_id=getattr(self, "_ev_caption_id", None),
                                           call=getattr(self, "_ev_call", 0), attempt=getattr(self, "_ev_attempt", 0),
                                           **rec)) + "\n")

        def _ev_config(self) -> dict:
            keys = ("temperature", "temperature_increase", "max_temperature", "top_k", "top_p", "max_brick_rejections",
                    "max_regenerations", "max_bricks", "use_logit_masking", "world_dim", "use_gurobi", "device",
                    "guard_mode", "guard_max_rejections", "guard_max_rollbacks")
            fn = getattr(self, "instruction_fn", None)
            return {k: getattr(self, k, None) for k in keys} | {"instruction_fn": getattr(fn, "__name__", None)}

        # ---- copy of upstream _generate_brick_with_logit_masking that also records the candidate's token logprob
        # sums. It is used only while logging. lp_s = under the sampling distribution (temperature + mask, from
        # generate's scores); lp_m = under the raw model logits (T = 1, no mask). Same calls, same sampling. ----
        def _generate_brick_with_logit_masking(self, prompt=None, temperature=None):
            if getattr(self, "_ev", None) is None:
                return super()._generate_brick_with_logit_masking(prompt, temperature)
            import torch
            from brickgpt.data import max_brick_dimension
            if temperature is None:
                temperature = self.temperature
            allowed_dims = tuple(str(i) for i in range(1, max_brick_dimension + 1))
            allowed_posns = tuple(str(i) for i in range(self.world_dim))
            result_ids, lp_s, lp_m = [], 0.0, 0.0
            for allowed_strs in [
                allowed_dims + (self.llm.tokenizer.eos_token,), ('x',), allowed_dims,
                (' (',), allowed_posns, (',',), allowed_posns, (',',), allowed_posns, (')\n',),
            ]:
                ids, out = self.llm(
                    prompt,
                    return_as_ids=True,
                    return_dict=True,
                    max_new_tokens=1,
                    temperature=temperature,
                    top_k=None,
                    top_p=None,
                    logits_processor=self._build_allow_tokens_logits_processor(allowed_strs),
                    output_scores=True,
                    output_logits=True,
                )
                next_token_id = ids[0]
                tok = int(next_token_id)
                lp_s += float(torch.log_softmax(out["scores"][0][0].float(), -1)[tok])
                lp_m += float(torch.log_softmax(out["logits"][0][0].float(), -1)[tok])
                result_ids.append(next_token_id)

                if next_token_id == self.llm.tokenizer.eos_token_id:  # Generation is finished
                    break
                if prompt is not None:
                    prompt = None  # Only use prompt on first iteration; continue generation thereafter
            self._ev_cand_lp = (round(lp_s, 5), round(lp_m, 5), len(result_ids))
            return self.llm.tokenizer.decode(result_ids, skip_special_tokens=True)

        # ---- reject mode: copy of upstream generate_brick_with_rejection_sampling + 2 guard checks ----
        def generate_brick_with_rejection_sampling(self, prompt=None, bricks=BrickStructure([])):
            if self.guard_mode not in ("reject", "feedback"):
                return super().generate_brick_with_rejection_sampling(prompt, bricks)
            rejection_reasons, rejected_bricks = Counter(), set()
            existing = [as_tuple(br) for br in bricks.bricks]
            n_guard = 0
            brick, temperature = "", self.temperature
            logging = getattr(self, "_ev", None) is not None
            if logging:
                t0, cands = time.time(), []
                step, prefix_txt = len(existing), bricks.to_txt()
            gave_up, result = False, None
            fb, injected, kill_top = self.guard_mode == "feedback", False, None
            n_notes, prefix_clean = 0, (bricks.to_txt() if self.guard_mode == "feedback" else "")
            for generation_num in range(self.max_brick_rejections + 1):
                self.llm.save_state()
                brick = self.generate_brick(prompt, temperature=temperature)
                if logging:
                    lp = self._ev_cand_lp or (None, None, None)
                    self._ev_cand_lp = None
                    cand = dict(i=generation_num, brick=brick, temp=round(temperature, 6), lp_s=lp[0], lp_m=lp[1],
                                ntok=lp[2])
                    cands.append(cand)
                if not brick:   # EOS
                    # EOS cap is per caption (not per brick): rejecting EOS forever would just make builds longer.
                    # Only reject while some ungrounded component can still be rescued (top >= z_last - 1).
                    n_eos = self.guard_stats["guard_eos"] + rejection_reasons["guard_eos"]
                    resc_c = ([c for c in components(existing)
                               if not c["grounded"] and c["top"] >= existing[-1][4] - 1]
                              if n_eos < self.guard_max_rejections and existing else [])
                    rescuable = [c["idx"] for c in resc_c]
                    if rescuable:
                        self.llm.rollback_to_saved_state()
                        rejection_reasons.update(["guard_eos"])
                        if fb:                                       # tell the model, then resample after the note
                            txt = feedback_text("", min(c["top"] for c in resc_c))
                            self._rebuild_context(prefix_clean + txt)   # v2: clean prefix + latest note only
                            injected = True
                        if logging:
                            cand.update(reason="eos", outcome="rejected", rescuable=rescuable)
                            if fb:
                                cand.update(injected=txt)
                        continue
                    if logging:
                        cand.update(reason="eos", outcome="accepted", n_eos_before=n_eos,
                                    rescuable=[c["idx"] for c in components(existing) if not c["grounded"]
                                               and c["top"] >= existing[-1][4] - 1] if existing else [])
                    break
                if self.max_brick_rejections == 0:
                    if logging:
                        cand.update(reason="unchecked", outcome="accepted")
                    break
                result = self._try_adding_brick(brick, bricks, rejected_bricks)
                nd = new_dead(existing, as_tuple(Brick.from_txt(brick))) if result == "success" else []
                if nd:                                               # == would_kill(...)
                    if n_guard < self.guard_max_rejections:
                        result = "guard_dead_component"
                        n_guard += 1
                        kill_top = min(c["top"] for c in nd)
                    else:
                        rejection_reasons.update(["guard_gave_up"])   # accepted anyway
                        gave_up = True
                        if logging:
                            cand.update(gave_up=True)
                if result == "success":
                    if logging:
                        cand.update(reason="success", outcome="accepted")
                    break
                if generation_num == self.max_brick_rejections:
                    if logging:
                        cand.update(reason=result, outcome="accepted", forced=True)
                    break
                self.llm.rollback_to_saved_state()
                rejection_reasons.update([result])
                rejected_bricks.add(brick)
                if fb and result == "guard_dead_component":         # rejected line + note go into the context
                    n_notes += 1
                    txt = feedback_text(brick, kill_top) if n_notes <= FB_MAX_NOTES else ""
                    self._rebuild_context(prefix_clean + txt)   # v2: latest note only; "" = back to clean bricks
                    injected = True
                if logging:
                    cand.update(reason=result, outcome="rejected")
                    if fb and result == "guard_dead_component":
                        cand.update(injected=txt)
                if result == "already_rejected":
                    temperature = min(self.max_temperature, temperature + self.temperature_increase)
            self.guard_stats.update(k for k in rejection_reasons.elements() if k.startswith("guard_"))
            if fb and injected and brick:                            # clean context again: prefix + accepted brick
                self._rebuild_context(bricks.to_txt() + (brick if brick.endswith("\n") else brick + "\n"))
            if logging:
                self._log("step", step=step, prefix_bricks=prefix_txt, cands=cands, accepted=brick, n_guard=n_guard,
                          gave_up=gave_up, forced=bool(brick) and result is not None and result != "success",
                          dt=round(time.time() - t0, 4))
            return brick, rejection_reasons

        # ---- rollback mode: stop the structure as soon as a component dies ----
        def _generate_structure(self, caption, starting_bricks=BrickStructure([])):
            if self.guard_mode != "rollback":
                if getattr(self, "_ev", None) is not None:
                    self._ev_attempt += 1          # = regeneration index within this caption (event log only)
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

        # ---- feedback mode: put text into the model's context (never into the structure) ----
        def _inject(self, text: str):
            """Append text after the current context. After a rollback the KV cache covers the context minus its last
            token, so the next generate call encodes the injected tokens too."""
            import torch
            ids = self.llm.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            cur = self.llm.input_ids_cache
            self.llm.input_ids_cache = torch.cat([cur, ids.to(cur.device)], dim=1)

        def _rebuild_context(self, assistant_txt: str):
            """Replace the context by the clean chat prompt + assistant_txt (bricks only, no notes), with an empty
            KV cache, so the next generate call re-encodes it."""
            from transformers.cache_utils import DynamicCache
            msgs = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": self.instruction_fn(self._fb_caption)},
                    {"role": "assistant", "content": assistant_txt}]
            ids = self.llm.tokenizer.apply_chat_template(msgs, continue_final_message=True, return_tensors="pt")
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            dev = self.llm.input_ids_cache.device if self.llm.input_ids_cache is not None else "cpu"
            self.llm.input_ids_cache = ids.to(dev)
            self.llm.kv_cache = DynamicCache()

        def __call__(self, caption):
            self.guard_stats = Counter()
            self._fb_caption = caption
            logging = getattr(self, "_ev", None) is not None
            if logging:
                self._ev_call += 1
                self._ev_attempt = -1
                self._ev_caption_id = hashlib.sha256(caption.encode()).hexdigest()[:16]
                t0 = time.time()
                self._log("caption_begin", caption=caption, meta=dict(getattr(self, "_ev_meta", {}) or {}),
                          config=self._ev_config(), static=getattr(self, "_ev_static", {}), t=round(t0, 3))
            out = super().__call__(caption)
            out["guard_stats"] = dict(self.guard_stats)
            # run_baseline / rollback_logger only save rejection_reasons: store the guard stats there too
            out["rejection_reasons"] = Counter(out["rejection_reasons"]) + Counter(
                {f"stats_{k}": v for k, v in self.guard_stats.items()})
            if logging:
                b = out.get("bricks")
                txt = b.to_txt() if hasattr(b, "to_txt") else str(b)
                bt = parse(txt)
                comps = components(bt) if bt else []
                zl = bt[-1][4] if bt else 0
                self._log("caption_end", output=txt, n_bricks=len(bt),
                          components=[dict(idx=c["idx"], grounded=c["grounded"], top=c["top"]) for c in comps],
                          floating_bricks=sum(len(c["idx"]) for c in comps if not c["grounded"]),
                          rescuable_at_end=[c["idx"] for c in comps if not c["grounded"] and c["top"] >= zl - 1],
                          guard_stats=dict(self.guard_stats), rejection_reasons=dict(out["rejection_reasons"]),
                          n_regenerations=out.get("n_regenerations"), dt=round(time.time() - t0, 3),
                          stability="not computed at generation (RB off): label + per-brick scores post hoc "
                                    "(classify_failures / stability_tol) from `output`")
            return out

    return GuardedBrickGPT
