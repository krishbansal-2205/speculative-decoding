"""Correctness tests for the speculative decoding algorithm.

Part A (torch-free, always runs): the NumPy reference implementation.
Part B (requires torch+transformers): the PyTorch engine against tiny
random-weight Llama-architecture models built locally from LlamaConfig
(no downloads). The 5,000-trial distributional-equivalence test is the
empirical proof that speculative decoding preserves the target model's
output distribution.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.numpy_reference import (DraftLM, ToyLM, ar_generate,  # noqa: E402
                                 exact_sequence_distribution,
                                 residual_distribution, softmax,
                                 spec_generate, speculative_sample_step)

try:
    import pytest
    HAVE_PYTEST = True
except ImportError:  # offline runner path
    HAVE_PYTEST = False


# ------------------------------- Part A ----------------------------------- #

def test_residual_distribution_valid():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = softmax(rng.standard_normal(64) * 3)
        q = softmax(rng.standard_normal(64) * 3)
        r = residual_distribution(p, q)
        assert np.all(r >= 0) and abs(r.sum() - 1.0) < 1e-9
        # residual must be zero wherever q >= p
        assert np.all(r[q >= p] == 0)
    # degenerate p == q falls back to p
    r = residual_distribution(p, p)
    assert abs(r.sum() - 1.0) < 1e-9


def test_acceptance_probability_clamped():
    rng = np.random.default_rng(1)
    p = softmax(rng.standard_normal(32))
    q = softmax(rng.standard_normal(32))
    ratios = np.minimum(1.0, p / np.maximum(q, 1e-300))
    assert np.all(ratios >= 0) and np.all(ratios <= 1)


def test_numpy_single_step_marginal_matches_target():
    """First emitted token of a spec step must be distributed as p (chi2)."""
    from scipy import stats
    rng = np.random.default_rng(2)
    target = ToyLM(vocab_size=40, order=1, seed=3, sharpness=2.0)
    draft = DraftLM(target, fidelity=0.4, noise_seed=9)
    n = 30000
    counts = np.zeros(40)
    for _ in range(n):
        toks, _, _ = speculative_sample_step(target, draft, [0], 3, rng)
        counts[toks[0]] += 1
    p = target.probs([0])
    keep = p * n >= 5
    c = np.append(counts[keep], counts[~keep].sum())
    e = np.append(p[keep] * n, p[~keep].sum() * n)
    _, pval = stats.chisquare(c, e * c.sum() / e.sum())
    assert pval > 0.001, f"distribution mismatch (p={pval})"


def test_numpy_sequence_level_equivalence_quick():
    from scipy import stats
    rng = np.random.default_rng(4)
    target = ToyLM(vocab_size=5, order=1, seed=5, sharpness=1.0)
    draft = DraftLM(target, fidelity=0.5, noise_seed=6)
    exact = exact_sequence_distribution(target, [0], 3)
    keys = sorted(exact)
    idx = {k: i for i, k in enumerate(keys)}
    n = 20000
    counts = np.zeros(len(keys))
    for _ in range(n):
        seq, _ = spec_generate(target, draft, [0], 3, 2, rng)
        counts[idx[tuple(seq[1:4])]] += 1
    e = np.array([exact[k] for k in keys]) * n
    keep = e >= 5
    c = np.append(counts[keep], counts[~keep].sum())
    e2 = np.append(e[keep], e[~keep].sum())
    _, pval = stats.chisquare(c, e2 * c.sum() / e2.sum())
    assert pval > 0.001, f"sequence distribution mismatch (p={pval})"


def test_generation_length_and_accounting():
    rng = np.random.default_rng(7)
    target = ToyLM(vocab_size=64, order=2, seed=8, sharpness=2.0)
    draft = DraftLM(target, fidelity=0.8, noise_seed=10)
    seq, st = spec_generate(target, draft, [1, 2, 3], 50, 4, rng)
    assert st.tokens_generated == 50 and len(seq) == 53
    assert st.draft_tokens_accepted <= st.draft_tokens_proposed
    assert 0.0 <= st.acceptance_rate <= 1.0
    assert st.tokens_per_cycle >= 1.0  # every cycle emits >= 1 token
    _, base = ar_generate(target, [1, 2, 3], 50, rng)
    assert base.target_positions_computed == 50


# ------------------------------- Part B ----------------------------------- #

def _tiny_pair():
    if HAVE_PYTEST:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
    from src.models import load_tiny_debug_pair
    return load_tiny_debug_pair(vocab_size=128, seed=0)


def test_torch_integration_short_generation():
    """End-to-end 10-token generation: no crash, valid continuation."""
    if HAVE_PYTEST:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
    import torch
    from src.baseline_decoder import generate_baseline
    from src.speculative_decoder import generate_speculative
    target, draft = _tiny_pair()
    ids = torch.randint(0, 128, (1, 8))
    g = torch.Generator().manual_seed(0)
    b = generate_baseline(target, ids, 10, generator=g)
    assert len(b["new_tokens"]) == 10
    r = generate_speculative(target, draft, ids, 10, gamma=3,
                             generator=torch.Generator().manual_seed(0))
    assert len(r.new_tokens) == 10
    assert r.sequence.shape[1] == 18
    assert all(0 <= t < 128 for t in r.new_tokens)
    rg = generate_speculative(target, draft, ids, 10, gamma=3, greedy=True)
    bg = generate_baseline(target, ids, 10, greedy=True)
    assert rg.new_tokens == bg["new_tokens"], \
        "greedy speculative decoding must exactly match greedy baseline"


def test_torch_kv_modes_agree_greedy():
    """truncate and recompute KV modes must produce identical greedy output."""
    if HAVE_PYTEST:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
    import torch
    from src.speculative_decoder import generate_speculative
    target, draft = _tiny_pair()
    ids = torch.randint(0, 128, (1, 6))
    a = generate_speculative(target, draft, ids, 12, gamma=4, greedy=True,
                             kv_mode="truncate")
    b = generate_speculative(target, draft, ids, 12, gamma=4, greedy=True,
                             kv_mode="recompute")
    assert a.new_tokens == b.new_tokens


def test_torch_distributional_equivalence_5000_trials():
    """The critical scientific claim: speculative decoding's first-token
    distribution equals plain target sampling (5,000 trials, chi-squared).
    Marked slow; ~1-3 min on CPU with the tiny debug pair."""
    if HAVE_PYTEST:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
    import torch
    from scipy import stats
    from src.baseline_decoder import generate_baseline
    from src.speculative_decoder import generate_speculative
    target, draft = _tiny_pair()
    ids = torch.tensor([[5, 17, 42, 99]])
    n = 5000
    base_counts = np.zeros(128)
    spec_counts = np.zeros(128)
    g = torch.Generator().manual_seed(123)
    for _ in range(n):
        b = generate_baseline(target, ids, 1, temperature=0.9, top_p=1.0,
                              generator=g)
        base_counts[b["new_tokens"][0]] += 1
        r = generate_speculative(target, draft, ids, 1, gamma=2,
                                 temperature=0.9, top_p=1.0, generator=g)
        spec_counts[r.new_tokens[0]] += 1
    # two-sample chi-squared on merged bins
    tot = base_counts + spec_counts
    keep = tot >= 10
    b = np.append(base_counts[keep], base_counts[~keep].sum())
    s = np.append(spec_counts[keep], spec_counts[~keep].sum())
    table = np.vstack([b, s])
    _, pval, _, _ = stats.chi2_contingency(table)
    assert pval > 0.001, f"spec and baseline distributions differ (p={pval})"


if HAVE_PYTEST:
    test_torch_distributional_equivalence_5000_trials = pytest.mark.slow(
        test_torch_distributional_equivalence_5000_trials)
