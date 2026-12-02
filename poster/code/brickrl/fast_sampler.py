"""Fast single-sequence BrickGPT brick sampler (AI-generated, Claude, 2026-12-01; see AI_USE_LOG.md).

Drop-in replacement for upstream BrickGPT._generate_brick_with_logit_masking + LLM KV handling. Same sampling
distribution, and (replay_rng=True) the SAME random stream as upstream, so with the same seed it should produce the
same bricks as upstream (up to rare fp ties). What changes:
  1. No HF generate(): a manual model forward per step (generate() has ~ms of Python setup per call, 10 calls/brick).
  2. Forced tokens ('x', ' (', ',', ',', ')\\n') are fed together with the sampled token before them:
     5 forwards per brick instead of 10 (2-token forward costs ~the same as 1-token at batch 1).
  3. save_state/rollback = remember cache length + crop (upstream deep-copies the whole KV cache every attempt).
  4. Optional dtype (bf16) -- NOT numerically identical to the fp32 eval setting; validate before use.
Sampling per slot is exactly upstream/HF: scores = logits(fp32) masked to allowed tokens / temperature;
probs = softmax(scores); torch.multinomial(probs, 1). Forced slots also call multinomial on their one-hot probs so the
RNG stream matches upstream. Logging (connectivity_guard event log v2): sets self._ev_cand_lp = (lp_s, lp_m, ntok)
exactly as the guard's logging override does.

Usage:
    model = G(cfg, ...)                    # any BrickGPT subclass (GuardedBrickGPT, LoggingBrickGPT, ...)
    enable_fast(model, dtype=None)         # None = keep fp32 (eval-comparable); torch.bfloat16 = faster, validate
"""
import types

import torch
from transformers.cache_utils import DynamicCache


class FastLLM:
    def __init__(self, llm, dtype=None):
        self.tokenizer, self.model, self.device = llm.tokenizer, llm.model, llm.device
        if dtype is not None:
            self.model.to(dtype)
        self.model.eval()
        self.cache, self.n, self.next_logits, self.saved = None, 0, None, None
        self.n_forward = 0

    @torch.inference_mode()
    def _forward(self, ids, keep):
        x = torch.tensor([ids], device=self.device)
        pos = torch.arange(self.n, self.n + len(ids), device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True, cache_position=pos,
                         position_ids=pos[None], logits_to_keep=keep)
        self.n += len(ids)
        self.n_forward += 1
        return out.logits[0].float()          # [keep, V], fp32 like HF generate

    def reset(self, prompt_ids):
        self.cache, self.n = DynamicCache(), 0
        self.next_logits = self._forward(prompt_ids, 1)[-1]

    def feed(self, ids):
        """Feed ids; returns logits rows predicting ids[1:] and the next token (len(ids) rows)."""
        rows = self._forward(ids, len(ids))
        self.next_logits = rows[-1]
        return rows

    # upstream LLM interface used by generate_brick_with_rejection_sampling
    def save_state(self):
        self.saved = (self.cache, self.n, self.next_logits)

    def rollback_to_saved_state(self):
        cache, n, nl = self.saved
        if cache is not None and cache is self.cache and self.n > n:
            cache.crop(n)
        self.cache, self.n, self.next_logits = cache, n, nl

    def __call__(self, *a, **k):
        raise RuntimeError("FastLLM: upstream llm() path disabled (feedback/_inject modes are not supported)")


def _slots(model):
    from brickgpt.data import max_brick_dimension
    tok = model.llm.tokenizer

    def ids(strs):
        t = [tok.tokenize(s) for s in strs]
        assert all(len(x) == 1 for x in t), strs
        return tok.convert_tokens_to_ids([x[0] for x in t])

    dims = tuple(str(i) for i in range(1, max_brick_dimension + 1))
    posn = tuple(str(i) for i in range(model.world_dim))
    spec = [dims + (tok.eos_token,), ('x',), dims, (' (',), posn, (',',), posn, (',',), posn, (')\n',)]
    return [torch.tensor(ids(s), device=model.llm.device) for s in spec]


@torch.inference_mode()
def _fast_generate_brick_with_logit_masking(self, prompt=None, temperature=None):
    L = self.llm
    if temperature is None:
        temperature = self.temperature
    if prompt is not None:
        if isinstance(prompt, str):
            prompt = L.tokenizer(prompt, return_tensors="pt")["input_ids"]
        L.reset(prompt[0].tolist())
    slots = self._fast_slot_ids
    logging = getattr(self, "_ev", None) is not None
    eos = L.tokenizer.eos_token_id
    gen = None  # default CUDA generator, same as HF generate
    result, lp_s, lp_m = [], 0.0, 0.0
    row = L.next_logits                       # logits predicting slot 0
    k = 0
    while k < 10:
        allowed = slots[k]
        scores = torch.full_like(row, float("-inf"))
        scores[allowed] = row[allowed]
        scores = scores / temperature
        probs = torch.softmax(scores, -1)
        t = int(torch.multinomial(probs[None], 1, generator=gen)[0, 0])
        if logging:
            lp_s += float(torch.log_softmax(scores, -1)[t])
            lp_m += float(torch.log_softmax(row, -1)[t])
        result.append(t)
        if t == eos:
            break
        # slot k+1 is forced: feed [t, forced] in one forward
        f = int(slots[k + 1][0])
        rows = L.feed([t, f])                 # rows[0] predicts f, rows[1] predicts slot k+2
        sc = torch.full_like(rows[0], float("-inf"))
        sc[slots[k + 1]] = rows[0][slots[k + 1]] / temperature
        torch.multinomial(torch.softmax(sc, -1)[None], 1, generator=gen)   # consume RNG like upstream
        if logging:
            lp_m += float(torch.log_softmax(rows[0], -1)[f])          # lp_s += log(1) = 0
        result.append(f)
        row = rows[1]
        k += 2
    if logging:
        self._ev_cand_lp = (round(lp_s, 5), round(lp_m, 5), len(result))
    return L.tokenizer.decode(result, skip_special_tokens=True)


def enable_fast(model, dtype=None):
    assert model.use_logit_masking, "fast path implements the logit-masking sampler only"
    assert getattr(model, "guard_mode", "reject") in ("reject", "off", "rollback"), "feedback mode not supported"
    model.llm = FastLLM(model.llm, dtype=dtype)
    model._fast_slot_ids = _slots(model)
    model._generate_brick_with_logit_masking = types.MethodType(_fast_generate_brick_with_logit_masking, model)
    return model
