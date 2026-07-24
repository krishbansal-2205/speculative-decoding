"""Custom speculative decoding engine, implemented from scratch.

Algorithm (Leviathan et al. 2023; Chen et al. 2023):

  1. The draft model proposes `gamma` tokens autoregressively, keeping the
     FULL probability vector q_i over the vocabulary at each step.
  2. The target model verifies all gamma tokens in a SINGLE parallel
     forward pass, yielding full target distributions p_1..p_{gamma+1}.
  3. Draft token x_i is accepted with probability min(1, p_i(x_i)/q_i(x_i)).
     On the first rejection, one token is resampled from the normalized
     residual distribution max(0, p_i - q_i) and the cycle ends.
  4. If all gamma tokens are accepted, one bonus token is drawn from
     p_{gamma+1}.

This procedure provably leaves the output distribution identical to
sampling from the target model alone (empirically verified in
tests/test_speculative_decoder.py and in the report's Section 7).

KV-cache handling (src/kv_cache_utils.py):
  * 'truncate'  — on rejection at position k, both caches are rolled back
                  to the last accepted position (tensor truncation).
  * 'recompute' — the naive comparison arm: caches are discarded every
                  cycle and the full prefix is re-encoded.

Cache-length invariant, maintained across cycles (L = len(sequence)):
  target cache holds exactly L-1 positions at the start of each cycle;
  draft cache holds L-1 or L-2 (the latter immediately after a bonus
  token, since the bonus token never passed through the draft model).
Each phase first feeds the "catch-up" chunk seq[cache_len:] so both modes
('truncate' with a warm cache, 'recompute' with an empty one) share one
code path.

Batching note: this engine implements batch size 1. Batched speculative
decoding with per-sequence variable acceptance lengths requires ragged KV
truncation (each sequence in the batch rolls back to a different length),
which HF caches do not support without per-sequence re-padding; the design
and cost implications are discussed in the report's Limitations section.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

try:
    from torch.profiler import record_function
except Exception:  # noqa: BLE001 - very old torch
    from contextlib import nullcontext

    def record_function(_name):  # type: ignore
        return nullcontext()

from .baseline_decoder import logits_to_probs, rand_scalar, sample_from
from .kv_cache_utils import kv_length, new_cache, truncate_kv


class PhaseTracker:
    """Shared mutable phase marker read by the pynvml sampling thread."""

    def __init__(self):
        self.phase = "idle"
        self.history: list[tuple[float, str]] = []

    def set(self, phase: str):
        self.phase = phase
        self.history.append((time.perf_counter(), phase))


@dataclass
class SpecDecodeResult:
    sequence: torch.Tensor = None
    new_tokens: list = field(default_factory=list)
    wall_time_s: float = 0.0
    time_to_first_token_s: float | None = None
    draft_time_s: float = 0.0
    verify_time_s: float = 0.0
    verify_cycles: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    bonus_tokens: int = 0
    accepted_lengths: list = field(default_factory=list)
    target_positions_computed: int = 0
    draft_positions_computed: int = 0

    @property
    def acceptance_rate(self):
        return (self.draft_tokens_accepted / self.draft_tokens_proposed
                if self.draft_tokens_proposed else float("nan"))

    @property
    def tokens_per_cycle(self):
        return (len(self.new_tokens) / self.verify_cycles
                if self.verify_cycles else float("nan"))

    @property
    def tokens_per_s(self):
        return (len(self.new_tokens) / self.wall_time_s
                if self.wall_time_s > 0 else float("nan"))


def _residual_sample(p: torch.Tensor, q: torch.Tensor,
                     generator=None) -> int:
    """Sample from norm(max(0, p - q)). p, q: [vocab]."""
    r = torch.clamp(p - q, min=0.0)
    s = r.sum()
    if s <= 0:                      # p == q exactly; rejection was impossible
        r, s = p, p.sum()
    return sample_from(r / s, generator)


@torch.inference_mode()
def generate_speculative(target, draft, input_ids: torch.Tensor,
                         max_new_tokens: int, gamma: int = 4,
                         temperature: float = 0.8, top_p: float = 0.95,
                         greedy: bool = False, kv_mode: str = "truncate",
                         eos_token_id: int | None = None,
                         generator: torch.Generator | None = None,
                         phase_tracker: PhaseTracker | None = None
                         ) -> SpecDecodeResult:
    """Speculative generation for a single sequence ([1, prompt_len])."""
    if input_ids.shape[0] != 1:
        raise NotImplementedError(
            "Batched speculative decoding (per-sequence variable acceptance "
            "lengths) is not implemented; see module docstring / report "
            "Limitations for the required ragged-cache design.")
    if kv_mode not in ("truncate", "recompute"):
        raise ValueError("kv_mode must be 'truncate' or 'recompute'")

    device = input_ids.device
    seq = input_ids[0].tolist()
    res = SpecDecodeResult()
    tracker = phase_tracker or PhaseTracker()

    target_past, draft_past = new_cache(), new_cache()
    target_len = draft_len = 0          # positions currently cached
    t0 = time.perf_counter()

    def adj(logits):                     # shared logits->probs transform
        return logits_to_probs(logits, temperature, top_p)[0]

    while len(res.new_tokens) < max_new_tokens:
        L = len(seq)

        # ---------------- draft phase: propose gamma tokens ---------------- #
        t_draft = time.perf_counter()
        tracker.set("draft")
        with record_function("draft_phase"):
            chunk = torch.tensor([seq[draft_len:]], device=device)
            out = draft(input_ids=chunk, past_key_values=draft_past,
                        use_cache=True)
            draft_past = out.past_key_values
            res.draft_positions_computed += chunk.shape[1]
            drafts, q_rows = [], []
            next_logits = out.logits[:, -1, :]
            for i in range(gamma):
                if greedy:
                    q = None      # q_rows unused on the greedy verify path
                    tok = int(torch.argmax(next_logits[0]))
                else:
                    q = adj(next_logits)
                    tok = sample_from(q, generator)
                drafts.append(tok)
                q_rows.append(q)
                if i < gamma - 1:
                    out = draft(input_ids=torch.tensor([[tok]], device=device),
                                past_key_values=draft_past, use_cache=True)
                    draft_past = out.past_key_values
                    res.draft_positions_computed += 1
                    next_logits = out.logits[:, -1, :]
            draft_len = kv_length(draft_past)          # == L + gamma - 1
        res.draft_time_s += time.perf_counter() - t_draft

        # ------------- verify phase: one parallel target pass -------------- #
        t_verify = time.perf_counter()
        tracker.set("verify")
        with record_function("verify_phase"):
            chunk = torch.tensor([seq[target_len:] + drafts], device=device)
            out = target(input_ids=chunk, past_key_values=target_past,
                         use_cache=True)
            target_past = out.past_key_values
            res.target_positions_computed += chunk.shape[1]
            # last gamma+1 rows: p-dist for drafts[0..gamma-1] and the bonus
            v_logits = out.logits[0, -(gamma + 1):, :]

            new_tokens, n_acc, full_accept = [], 0, False
            if greedy:
                p_argmax = torch.argmax(v_logits, dim=-1)
                for i in range(gamma):
                    if drafts[i] == int(p_argmax[i]):
                        new_tokens.append(drafts[i]); n_acc += 1
                    else:
                        new_tokens.append(int(p_argmax[i])); break
                else:
                    full_accept = True
                    new_tokens.append(int(p_argmax[gamma]))
            else:
                for i in range(gamma):
                    p = adj(v_logits[i:i + 1])
                    q, x = q_rows[i], drafts[i]
                    ratio = (p[x] / q[x]).item() if q[x] > 0 else 1.0
                    if rand_scalar(generator) < min(1.0, ratio):
                        new_tokens.append(x); n_acc += 1
                    else:
                        new_tokens.append(_residual_sample(p, q, generator))
                        break
                else:
                    full_accept = True
                    p_bonus = adj(v_logits[gamma:gamma + 1])
                    new_tokens.append(sample_from(p_bonus, generator))
        res.verify_time_s += time.perf_counter() - t_verify

        # ---------------- bookkeeping & cache rollback --------------------- #
        res.verify_cycles += 1
        res.draft_tokens_proposed += gamma
        res.draft_tokens_accepted += n_acc
        res.bonus_tokens += int(full_accept)
        res.accepted_lengths.append(n_acc)

        room = max_new_tokens - len(res.new_tokens)
        new_tokens = new_tokens[:room]
        stop = False
        if eos_token_id is not None and eos_token_id in new_tokens:
            new_tokens = new_tokens[:new_tokens.index(eos_token_id) + 1]
            stop = True
        seq.extend(new_tokens)
        res.new_tokens.extend(new_tokens)
        if res.time_to_first_token_s is None and res.new_tokens:
            res.time_to_first_token_s = time.perf_counter() - t0

        if kv_mode == "truncate":
            # invariant: caches hold len(seq)-1 positions (draft may be -2)
            target_past = truncate_kv(target_past, len(seq) - 1)
            target_len = len(seq) - 1
            draft_keep = min(draft_len, len(seq) - 1)
            draft_past = truncate_kv(draft_past, draft_keep)
            draft_len = draft_keep
        else:                                   # naive recompute arm
            target_past, draft_past = new_cache(), new_cache()
            target_len = draft_len = 0
        if stop:
            break

    tracker.set("idle")
    res.wall_time_s = time.perf_counter() - t0
    res.sequence = torch.tensor([seq], device=device)
    return res
