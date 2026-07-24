"""Standard token-by-token autoregressive decoding with a persistent KV
cache — the control condition for every benchmark.

Implemented manually (not via `model.generate`) so that timing hooks,
per-token latency, and the sampling code path exactly mirror the custom
speculative decoder, keeping the comparison apples-to-apples.
"""

from __future__ import annotations

import time

import torch

from .kv_cache_utils import new_cache


def rand_scalar(generator: torch.Generator | None = None) -> float:
    """Uniform scalar in [0,1). Drawn on the generator's device (CPU by
    default) so a CPU generator can drive sampling for CUDA tensors."""
    dev = generator.device if generator is not None else "cpu"
    return torch.rand(1, generator=generator, device=dev).item()


def sample_from(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """Inverse-CDF categorical sample from a [vocab] probability tensor.
    Device-agnostic (avoids torch.multinomial's generator/device coupling).

    Upcasts to float32 before the cumulative sum: a half-precision cumsum
    over a 100k+ vocabulary loses small probabilities entirely. Uses
    right-bisection (same semantics as the NumPy reference's
    side="right") so that a zero-probability token can never be selected,
    even when the uniform draw is exactly 0.0."""
    c = torch.cumsum(probs.float(), dim=-1)
    u = rand_scalar(generator) * c[-1].item()
    idx = int(torch.searchsorted(
        c, torch.tensor(u, device=c.device, dtype=c.dtype), right=True))
    return min(idx, probs.shape[-1] - 1)


def apply_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering on a [*, vocab] probability tensor (renormalized)."""
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sorted_probs, dim=-1)
    keep = cum - sorted_probs < top_p          # always keep the top token
    sorted_probs = sorted_probs * keep
    out = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return out / out.sum(dim=-1, keepdim=True)


def logits_to_probs(logits: torch.Tensor, temperature: float,
                    top_p: float) -> torch.Tensor:
    """Shared logits -> adjusted probability transform. Both the baseline and
    the speculative decoder MUST use this same transform for the target model
    so the output distributions are comparable/identical."""
    if temperature <= 0:
        raise ValueError("use greedy path for temperature == 0")
    # float32 upcast: some model classes/versions return half-precision
    # logits, and softmax/top-p/cumsum in fp16/bf16 over a large vocab
    # measurably distorts the sampling distribution.
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return apply_top_p(probs, top_p)


@torch.inference_mode()
def generate_baseline(model, input_ids: torch.Tensor, max_new_tokens: int,
                      temperature: float = 0.8, top_p: float = 0.95,
                      greedy: bool = False, eos_token_id: int | None = None,
                      generator: torch.Generator | None = None) -> dict:
    """Autoregressive generation. Returns sequence + timing metrics.

    input_ids: [1, prompt_len] on the model's device.
    """
    device = input_ids.device
    past = new_cache()
    t0 = time.perf_counter()

    out = model(input_ids=input_ids, past_key_values=past, use_cache=True)
    past = out.past_key_values
    step_times = []
    tokens = []
    next_logits = out.logits[:, -1, :]

    ttft = None
    for step in range(max_new_tokens):
        t_step = time.perf_counter()
        if greedy:
            nxt = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = logits_to_probs(next_logits, temperature, top_p)
            nxt = torch.tensor([[sample_from(probs[0], generator)]],
                               device=device)
        tokens.append(int(nxt))
        if ttft is None:
            ttft = time.perf_counter() - t0
        stop = eos_token_id is not None and int(nxt) == eos_token_id
        # only run a forward pass if another token will actually be
        # sampled — the old code ran one final forward whose logits were
        # never used, inflating baseline wall time vs. the speculative arm
        if not stop and step < max_new_tokens - 1:
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_logits = out.logits[:, -1, :]
        step_times.append(time.perf_counter() - t_step)
        if stop:
            break

    wall = time.perf_counter() - t0
    seq = torch.cat([input_ids,
                     torch.tensor([tokens], device=device)], dim=-1)
    return {
        "sequence": seq,
        "new_tokens": tokens,
        "wall_time_s": wall,
        "tokens_per_s": len(tokens) / wall if wall > 0 else float("nan"),
        "time_to_first_token_s": ttft,
        "mean_inter_token_latency_s":
            sum(step_times) / len(step_times) if step_times else float("nan"),
        "inter_token_latencies_s": step_times,
    }
