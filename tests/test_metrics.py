"""Tests for torch-free metric utilities (run anywhere)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import (acceptance_rate, expected_tokens_per_cycle,  # noqa: E402
                         summarize, theoretical_speedup, throughput)


def test_theoretical_speedup_limits():
    # alpha -> 0: at most one target token per cycle, pay the draft overhead
    assert abs(theoretical_speedup(0.0, 4, 0.1) - 1 / (4 * 0.1 + 1)) < 1e-12
    # alpha = 1, free draft: gamma+1 tokens per target pass
    assert abs(theoretical_speedup(1.0, 4, 0.0) - 5.0) < 1e-12
    # monotone increasing in alpha
    vals = [theoretical_speedup(a, 6, 0.05) for a in (0.1, 0.5, 0.9)]
    assert vals[0] < vals[1] < vals[2]


def test_theoretical_speedup_validation():
    for bad in ((-0.1, 4, 0.1), (1.1, 4, 0.1), (0.5, 0, 0.1), (0.5, 4, -1)):
        try:
            theoretical_speedup(*bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_expected_tokens_per_cycle():
    assert abs(expected_tokens_per_cycle(1.0, 4) - 5.0) < 1e-12
    assert abs(expected_tokens_per_cycle(0.0, 4) - 1.0) < 1e-12
    # geometric series check at alpha=0.5, gamma=2: 1 + .5 + .25 = 1.75
    assert abs(expected_tokens_per_cycle(0.5, 2) - 1.75) < 1e-12


def test_acceptance_and_throughput():
    assert acceptance_rate(3, 4) == 0.75
    assert math.isnan(acceptance_rate(0, 0))
    assert throughput(100, 2.0) == 50.0
    assert math.isnan(throughput(10, 0.0))


def test_summarize():
    s = summarize([1.0, 2.0, 3.0, float("nan"), None])
    assert s["n"] == 3 and abs(s["mean"] - 2.0) < 1e-12
    assert summarize([])["n"] == 0
