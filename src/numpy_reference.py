"""Pure-NumPy reference implementation of speculative decoding.

This module implements the exact rejection-sampling algorithm of
Leviathan et al. (2023) and Chen et al. (2023) against small synthetic
autoregressive "toy" language models. It serves three purposes:

1. A hardware-independent, mathematically transparent reference against
   which the PyTorch implementation (src/speculative_decoder.py) is written.
2. The engine for the distributional-equivalence correctness experiments
   (the central scientific claim of speculative decoding: the output
   distribution is *identical* to sampling from the target model alone).
3. A CPU-only fallback that produces real, measurable *algorithmic*
   quantities (acceptance rate, expected tokens per verify cycle,
   token-positions computed under different KV-cache strategies) when no
   GPU / model weights are available.

The toy LMs are deterministic hashed n-gram logit models: the logits for a
given context are a pure function of the last `order` tokens, generated
from a seeded hash. This gives a genuine autoregressive process with
controllable entropy ("sharpness") whose exact probabilities are known,
so empirical distributions can be tested against exact ones.

The draft model is constructed by mixing the target's logits with
independent noise: q_logits = fidelity * p_logits + (1 - fidelity) * noise.
`fidelity` therefore controls the draft/target divergence and hence the
acceptance rate, mimicking draft models of varying quality.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ToyLM",
    "DraftLM",
    "softmax",
    "sample_cat",
    "speculative_sample_step",
    "spec_generate",
    "ar_generate",
    "exact_sequence_distribution",
]


# --------------------------------------------------------------------------- #
# Toy autoregressive language models
# --------------------------------------------------------------------------- #

def _hashed_logits(seed: int, key: tuple, vocab_size: int) -> np.ndarray:
    """Deterministic pseudo-random standard-normal logits for a context key."""
    digest = hashlib.blake2b(
        repr((seed, key)).encode("utf-8"), digest_size=8
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    return rng.standard_normal(vocab_size)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


class ToyLM:
    """Hashed n-gram logit model: an exact, deterministic autoregressive LM."""

    def __init__(self, vocab_size: int = 512, order: int = 3, seed: int = 0,
                 sharpness: float = 2.0):
        self.vocab_size = vocab_size
        self.order = order
        self.seed = seed
        self.sharpness = sharpness
        self._logit_cache: dict[tuple, np.ndarray] = {}
        self._prob_cache: dict[tuple, np.ndarray] = {}

    def _key(self, ctx) -> tuple:
        return tuple(ctx[-self.order:]) if self.order > 0 else ()

    def logits(self, ctx) -> np.ndarray:
        key = self._key(ctx)
        out = self._logit_cache.get(key)
        if out is None:
            out = _hashed_logits(self.seed, key, self.vocab_size) * self.sharpness
            self._logit_cache[key] = out
        return out

    def probs(self, ctx) -> np.ndarray:
        key = self._key(ctx)
        out = self._prob_cache.get(key)
        if out is None:
            out = softmax(self.logits(ctx))
            self._prob_cache[key] = out
        return out


class DraftLM(ToyLM):
    """Draft model: target logits mixed with independent noise.

    fidelity=1.0 -> identical to target (acceptance rate -> 1)
    fidelity=0.0 -> independent of target (low acceptance rate)
    """

    def __init__(self, target: ToyLM, fidelity: float, noise_seed: int = 1234,
                 sharpness: float | None = None):
        super().__init__(target.vocab_size, target.order, noise_seed,
                         target.sharpness if sharpness is None else sharpness)
        self.target = target
        self.fidelity = float(fidelity)

    def logits(self, ctx) -> np.ndarray:
        key = self._key(ctx)
        out = self._logit_cache.get(key)
        if out is None:
            noise = _hashed_logits(self.seed, key, self.vocab_size) * self.sharpness
            out = self.fidelity * self.target.logits(ctx) + (1.0 - self.fidelity) * noise
            self._logit_cache[key] = out
        return out


# --------------------------------------------------------------------------- #
# Sampling primitives
# --------------------------------------------------------------------------- #

def sample_cat(p: np.ndarray, rng: np.random.Generator) -> int:
    """Sample an index from a categorical distribution via inverse CDF."""
    c = np.cumsum(p)
    idx = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    return min(idx, len(p) - 1)


def residual_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Normalized residual max(0, p - q) used on rejection.

    Guaranteed to be a valid probability distribution whenever p != q;
    if p == q exactly (mass sums to 0) rejection is impossible anyway,
    but we fall back to p for numerical safety.
    """
    r = np.maximum(p - q, 0.0)
    s = r.sum()
    if s <= 0.0:
        return p
    return r / s


# --------------------------------------------------------------------------- #
# Speculative decoding (Leviathan et al. 2023, Algorithm 1)
# --------------------------------------------------------------------------- #

@dataclass
class SpecStats:
    """Accounting for one generation run."""
    tokens_generated: int = 0
    verify_cycles: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    bonus_tokens: int = 0
    # token-positions pushed through each model's forward pass — the
    # hardware-independent cost model used for the KV-strategy comparison
    target_positions_computed: int = 0
    draft_positions_computed: int = 0
    accepted_lengths: list = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return float("nan")
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def tokens_per_cycle(self) -> float:
        if self.verify_cycles == 0:
            return float("nan")
        return self.tokens_generated / self.verify_cycles


def speculative_sample_step(target, draft, ctx: list, gamma: int,
                            rng: np.random.Generator):
    """One draft-propose / target-verify cycle. Returns (new_tokens, n_accepted).

    Implements exactly:
      - draft proposes gamma tokens autoregressively, keeping full q vectors
      - target evaluates p at all gamma positions (+ the bonus position)
      - token i accepted with prob min(1, p_i(x_i) / q_i(x_i))
      - on rejection at i: resample from norm(max(0, p_i - q_i))
      - on full acceptance: draw one bonus token from p_{gamma+1}
    """
    work = list(ctx)
    drafts, q_dists = [], []
    for _ in range(gamma):
        q = draft.probs(work)
        tok = sample_cat(q, rng)
        drafts.append(tok)
        q_dists.append(q)
        work.append(tok)

    # Target distributions p_1..p_{gamma+1}: p_i conditions on ctx + drafts[:i-1].
    p_dists = []
    work = list(ctx)
    for i in range(gamma + 1):
        p_dists.append(target.probs(work))
        if i < gamma:
            work.append(drafts[i])

    new_tokens = []
    n_accepted = 0
    for i in range(gamma):
        p, q, x = p_dists[i], q_dists[i], drafts[i]
        if rng.random() < min(1.0, p[x] / max(q[x], 1e-300)):
            new_tokens.append(x)
            n_accepted += 1
        else:
            new_tokens.append(sample_cat(residual_distribution(p, q), rng))
            return new_tokens, n_accepted, False
    # all gamma accepted -> bonus token from the target's next distribution
    new_tokens.append(sample_cat(p_dists[gamma], rng))
    return new_tokens, n_accepted, True


def spec_generate(target, draft, prompt: list, max_new_tokens: int, gamma: int,
                  rng: np.random.Generator, kv_mode: str = "truncate") -> tuple:
    """Full speculative generation with explicit cost accounting.

    kv_mode:
      'truncate'  — KV caches rolled back to the last accepted position;
                    each verify pass computes the 1-token catch-up plus
                    gamma fresh positions, and each draft pass gamma
                    (after a rejection) or gamma+1 (after a bonus token).
      'recompute' — caches discarded every cycle; the target recomputes
                    the entire prefix plus the drafts every verify pass
                    and the draft recomputes the prefix before proposing.
    Position counts include the one-time prompt prefill, exactly matching
    the torch engine's *_positions_computed accounting.
    """
    assert kv_mode in ("truncate", "recompute")
    seq = list(prompt)
    stats = SpecStats()
    # Mirror the torch engine's cache-length bookkeeping exactly, so the
    # position counts here equal src/speculative_decoder.py's
    # *_positions_computed (including the one-time prompt prefill and the
    # draft catch-up chunk, which is 1 token after a rejection and 2 after
    # a bonus token — the old flat "gamma + 1 per cycle" approximation
    # overcounted the draft and undercounted the prefill).
    target_len = draft_len = 0          # positions currently cached
    while stats.tokens_generated < max_new_tokens:
        L = len(seq)
        # draft phase: catch-up chunk seq[draft_len:], then gamma-1 singles
        stats.draft_positions_computed += (L - draft_len) + (gamma - 1)
        draft_len = L + gamma - 1
        # verify phase: one pass over seq[target_len:] + the gamma drafts
        stats.target_positions_computed += (L - target_len) + gamma
        target_len = L + gamma
        new_tokens, n_acc, full = speculative_sample_step(
            target, draft, seq, gamma, rng)
        # trim overshoot so every run generates exactly max_new_tokens
        room = max_new_tokens - stats.tokens_generated
        new_tokens = new_tokens[:room]
        stats.verify_cycles += 1
        stats.draft_tokens_proposed += gamma
        stats.draft_tokens_accepted += n_acc
        stats.bonus_tokens += int(full)
        stats.accepted_lengths.append(n_acc)
        stats.tokens_generated += len(new_tokens)
        seq.extend(new_tokens)
        if kv_mode == "truncate":
            target_len = len(seq) - 1
            draft_len = min(draft_len, len(seq) - 1)
        else:                            # naive recompute: caches discarded
            target_len = draft_len = 0
    return seq, stats


def ar_generate(target, prompt: list, max_new_tokens: int,
                rng: np.random.Generator) -> tuple:
    """Baseline autoregressive sampling with a persistent KV cache
    (1 target position computed per generated token)."""
    seq = list(prompt)
    stats = SpecStats()
    for _ in range(max_new_tokens):
        seq.append(sample_cat(target.probs(seq), rng))
        stats.tokens_generated += 1
        stats.verify_cycles += 1
        stats.target_positions_computed += 1
    return seq, stats


# --------------------------------------------------------------------------- #
# Exact enumeration (for sequence-level correctness testing)
# --------------------------------------------------------------------------- #

def exact_sequence_distribution(target: ToyLM, prompt: list, length: int) -> dict:
    """Exact probability of every possible continuation of `length` tokens.

    Feasible only for tiny vocabularies; used to chi-square-test the
    empirical sequence distribution produced by speculative decoding.
    """
    out: dict[tuple, float] = {}

    def rec(ctx, logp, depth, acc):
        if depth == length:
            out[tuple(acc)] = float(np.exp(logp))
            return
        p = target.probs(ctx)
        for tok in range(target.vocab_size):
            rec(ctx + [tok], logp + np.log(p[tok]), depth + 1, acc + [tok])

    rec(list(prompt), 0.0, 0, [])
    return out
