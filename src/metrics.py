"""Torch-free metric utilities shared by the PyTorch pipeline, the NumPy
reference, and the report generator."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict


def theoretical_speedup(alpha: float, gamma: int, c: float) -> float:
    """Expected wall-clock speedup from Leviathan et al. (2023), Eq. (1):

        E[speedup] = (1 - alpha^(gamma+1)) / ((1 - alpha) * (gamma * c + 1))

    alpha : per-token acceptance rate (assumed i.i.d.)
    gamma : number of draft tokens per verify cycle
    c     : cost ratio (draft forward time / target forward time)
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if gamma < 1:
        raise ValueError("gamma must be >= 1")
    if c < 0:
        raise ValueError("c must be >= 0")
    if alpha == 1.0:
        return (gamma + 1) / (gamma * c + 1)
    return (1 - alpha ** (gamma + 1)) / ((1 - alpha) * (gamma * c + 1))


def expected_tokens_per_cycle(alpha: float, gamma: int) -> float:
    """E[number of tokens emitted per verify cycle] = (1 - a^(g+1)) / (1 - a)."""
    if alpha == 1.0:
        return gamma + 1
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def acceptance_rate(accepted: int, proposed: int) -> float:
    return float("nan") if proposed == 0 else accepted / proposed


def throughput(tokens: int, seconds: float) -> float:
    return float("nan") if seconds <= 0 else tokens / seconds


@dataclass
class RunMetrics:
    """Canonical per-run record written to results/raw/*.json."""
    method: str                      # 'baseline' | 'spec_custom' | 'vllm' | 'vllm_spec' | 'numpy_sim'
    decoding: str                    # 'greedy' | 'sampling'
    gamma: int | None
    kv_mode: str | None              # 'truncate' | 'recompute' | None
    model_pair: str
    prompt_id: str
    prompt_category: str
    trial: int
    tokens_generated: int
    wall_time_s: float
    tokens_per_s: float
    time_to_first_token_s: float | None = None
    mean_inter_token_latency_s: float | None = None
    acceptance_rate: float | None = None
    tokens_per_cycle: float | None = None
    verify_cycles: int | None = None
    target_positions_computed: int | None = None
    draft_positions_computed: int | None = None
    peak_gpu_mem_mb: float | None = None
    mean_gpu_util_pct: float | None = None
    peak_gpu_util_pct: float | None = None
    batch_size: int = 1
    notes: str = ""

    def to_dict(self):
        return asdict(self)


def summarize(values):
    """mean ± std helper tolerant of NaNs/empties."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
    return {"mean": mean, "std": math.sqrt(var), "n": n}
