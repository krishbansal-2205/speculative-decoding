#!/usr/bin/env python3
"""CPU-only algorithmic experiments for speculative decoding (no GPU needed).

Everything measured here is *real* and hardware-independent:

  E1  Single-step distributional equivalence — the rejection-sampling step
      is executed 200k times against known (p, q) pairs and the empirical
      output distribution is chi-square-tested against the EXACT target p.
  E2  Sequence-level equivalence — full multi-cycle speculative decoding
      (draft loop, parallel verify, residual resampling, bonus tokens) on a
      tiny-vocab toy LM whose exact sequence distribution is enumerable;
      150k generated sequences are tested against exact probabilities, with
      plain autoregressive sampling as the noise-floor control.
  E3  Acceptance-rate / algorithmic-speedup sweep — gamma in {2,4,6,8,12}
      across four prompt-category regimes (draft fidelity x entropy),
      measuring acceptance rate and tokens-per-verify-cycle against the
      Leviathan et al. theoretical curve.
  E4  KV-cache strategy accounting — token-positions pushed through each
      model per generated token under 'truncate' vs naive 'recompute'.

What is NOT measured here: GPU wall-clock throughput, latency, VRAM, GPU
utilization, or vLLM comparisons — those require the GPU pipeline
(scripts/run_all_experiments.sh on CUDA hardware) and are reported as
environment limitations, never fabricated.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.numpy_reference import (DraftLM, ToyLM, ar_generate,  # noqa: E402
                                 exact_sequence_distribution,
                                 residual_distribution, softmax,
                                 spec_generate)

RAW = ROOT / "results" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

def _stable_seed(s: str) -> int:
    """Deterministic string -> seed. Python's built-in hash() is salted per
    process (PYTHONHASHSEED), which silently made the E3/E4 sweeps
    non-reproducible run to run despite the fixed master seed."""
    return int.from_bytes(
        hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")


CATEGORY_REGIMES = {
    # category: (target sharpness -> entropy, draft fidelity -> quality)
    # Low-entropy + high-fidelity regimes mimic code/factual continuation;
    # high-entropy + lower fidelity mimic open-ended long-form generation.
    "factual_qa": {"sharpness": 3.0, "fidelity": 0.85},
    "code": {"sharpness": 4.0, "fidelity": 0.92},
    "summarization": {"sharpness": 2.5, "fidelity": 0.80},
    "long_form": {"sharpness": 1.5, "fidelity": 0.70},
}


def _merged_chisq(counts: np.ndarray, expected: np.ndarray,
                  min_expected: float = 5.0):
    """One-sample chi-squared with small-expected-count bins merged
    (standard validity requirement)."""
    order = np.argsort(expected)[::-1]
    counts, expected = counts[order], expected[order]
    m_counts, m_exp = [], []
    acc_c = acc_e = 0.0
    for c, e in zip(counts, expected):
        acc_c += c
        acc_e += e
        if acc_e >= min_expected:
            m_counts.append(acc_c)
            m_exp.append(acc_e)
            acc_c = acc_e = 0.0
    if acc_e > 0 and m_exp:
        m_counts[-1] += acc_c
        m_exp[-1] += acc_e
    m_counts, m_exp = np.array(m_counts), np.array(m_exp)
    m_exp *= m_counts.sum() / m_exp.sum()   # renormalize rounding drift
    stat, p = stats.chisquare(m_counts, m_exp)
    return float(stat), float(p), len(m_exp)


def _vectorized_spec_step(p: np.ndarray, q: np.ndarray, n: int,
                          rng: np.random.Generator) -> np.ndarray:
    """N independent single-position speculative samples given fixed p, q."""
    cq = np.cumsum(q)
    x = np.searchsorted(cq, rng.random(n) * cq[-1], side="right")
    x = np.minimum(x, len(q) - 1)
    accept = rng.random(n) < np.minimum(1.0, p[x] / np.maximum(q[x], 1e-300))
    r = residual_distribution(p, q)
    cr = np.cumsum(r)
    n_rej = int((~accept).sum())
    resampled = np.minimum(
        np.searchsorted(cr, rng.random(n_rej) * cr[-1], side="right"),
        len(r) - 1)
    out = x.copy()
    out[~accept] = resampled
    return out


# --------------------------------------------------------------------------- #
def e1_single_step(cfg, rng):
    n = cfg["single_step_trials"]
    vocab = 200
    base = ToyLM(vocab_size=vocab, order=1, seed=7, sharpness=2.0)
    p = base.probs([0])
    scenarios = {
        "high_fidelity_draft": softmax(np.log(p) * 0.9 +
                                       0.1 * ToyLM(vocab, 1, 99).logits([0])),
        "low_fidelity_draft": softmax(np.log(p) * 0.3 +
                                      0.7 * ToyLM(vocab, 1, 99).logits([0]) * 2),
        "adversarial_disjoint": softmax(
            np.where(np.arange(vocab) < vocab // 2, -8.0, 2.0)
            + 0.3 * ToyLM(vocab, 1, 55).logits([0])),
    }
    results = {}
    for name, q in scenarios.items():
        toks = _vectorized_spec_step(p, q, n, rng)
        counts = np.bincount(toks, minlength=vocab).astype(float)
        expected = p * n
        chi, pval, dof = _merged_chisq(counts, expected)
        emp = counts / n
        # control: direct sampling from p, same tests (noise floor)
        cp = np.cumsum(p)
        direct = np.minimum(np.searchsorted(cp, rng.random(n) * cp[-1],
                                            side="right"), vocab - 1)
        dcounts = np.bincount(direct, minlength=vocab).astype(float)
        dchi, dpval, _ = _merged_chisq(dcounts, expected)
        results[name] = {
            "n_trials": n,
            "mean_acceptance_prob": float(np.minimum(1.0, p / np.maximum(q, 1e-300)).dot(q)),
            "spec": {"chi2": chi, "p_value": pval, "dof": dof,
                     "tv_distance": float(0.5 * np.abs(emp - p).sum()),
                     "kl_exact_emp": float(stats.entropy(p, np.maximum(emp, 1e-12)))},
            "direct_sampling_control": {"chi2": dchi, "p_value": dpval,
                                        "tv_distance": float(0.5 * np.abs(dcounts / n - p).sum())},
            "exact_p": p.tolist(),
            "draft_q": q.tolist(),
            "empirical_spec": emp.tolist(),
        }
        print(f"  E1[{name}]: alpha={results[name]['mean_acceptance_prob']:.3f} "
              f"chi2 p={pval:.3f} TV={results[name]['spec']['tv_distance']:.4f} "
              f"(control p={dpval:.3f})")
    (RAW / "sim_single_step.json").write_text(json.dumps(results))
    return results


def e2_sequence_level(cfg, rng):
    vocab, length = cfg["sequence_vocab"], cfg["sequence_len"]
    n = cfg["sequence_trials"]
    gamma = 3
    target = ToyLM(vocab_size=vocab, order=2, seed=11, sharpness=1.2)
    draft = DraftLM(target, fidelity=0.6, noise_seed=42)
    prompt = [0, 1]
    exact = exact_sequence_distribution(target, prompt, length)
    keys = sorted(exact)
    key_index = {k: i for i, k in enumerate(keys)}
    exact_p = np.array([exact[k] for k in keys])
    exact_p /= exact_p.sum()

    def run_arm(fn, label):
        counts = np.zeros(len(keys))
        t0 = time.perf_counter()
        agg = {"proposed": 0, "accepted": 0}
        for _ in range(n):
            seq, st = fn()
            counts[key_index[tuple(seq[len(prompt):len(prompt) + length])]] += 1
            agg["proposed"] += st.draft_tokens_proposed
            agg["accepted"] += st.draft_tokens_accepted
        chi, pval, dof = _merged_chisq(counts, exact_p * n)
        emp = counts / n
        out = {"chi2": chi, "p_value": pval, "dof": dof,
               "tv_distance": float(0.5 * np.abs(emp - exact_p).sum()),
               "kl_exact_emp": float(stats.entropy(exact_p, np.maximum(emp, 1e-12))),
               "wall_s": time.perf_counter() - t0,
               "empirical": emp.tolist()}
        if agg["proposed"]:
            out["acceptance_rate"] = agg["accepted"] / agg["proposed"]
        print(f"  E2[{label}]: chi2 p={pval:.3f} TV={out['tv_distance']:.4f} "
              f"dof={dof} ({out['wall_s']:.1f}s)")
        return out

    results = {
        "config": {"vocab": vocab, "length": length, "n_trials": n,
                   "gamma": gamma, "n_outcomes": len(keys),
                   "draft_fidelity": 0.6},
        "exact_probs": exact_p.tolist(),
        "spec": run_arm(lambda: spec_generate(target, draft, prompt, length,
                                              gamma, rng), "speculative"),
        "ar_control": run_arm(lambda: ar_generate(target, prompt, length, rng),
                              "autoregressive control"),
    }
    (RAW / "sim_sequence_level.json").write_text(json.dumps(results))
    return results


def e3_acceptance_speedup(cfg, rng):
    import pandas as pd
    gammas = [2, 4, 6, 8, 12]
    rows = []
    for cat, regime in CATEGORY_REGIMES.items():
        target = ToyLM(vocab_size=512, order=3, seed=_stable_seed(cat),
                       sharpness=regime["sharpness"])
        draft = DraftLM(target, fidelity=regime["fidelity"],
                        noise_seed=_stable_seed(cat + "d"))
        prompts = [rng.integers(0, 512, size=16).tolist()
                   for _ in range(cfg["acceptance_prompts_per_category"])]
        for gamma in gammas:
            for trial in range(cfg["acceptance_trials"]):
                for pid, prompt in enumerate(prompts):
                    t0 = time.perf_counter()
                    _seq, st = spec_generate(
                        target, draft, prompt, cfg["acceptance_new_tokens"],
                        gamma, rng)
                    rows.append({
                        "method": "spec_sim", "category": cat, "gamma": gamma,
                        "trial": trial, "prompt_id": f"{cat}_{pid:02d}",
                        "acceptance_rate": st.acceptance_rate,
                        "tokens_per_cycle": st.tokens_per_cycle,
                        "verify_cycles": st.verify_cycles,
                        "tokens": st.tokens_generated,
                        "target_positions": st.target_positions_computed,
                        "draft_positions": st.draft_positions_computed,
                        "target_positions_per_token":
                            st.target_positions_computed / st.tokens_generated,
                        "tokens_per_target_pass":
                            st.tokens_generated / st.verify_cycles,
                        "sim_wall_s": time.perf_counter() - t0,
                    })
        print(f"  E3[{cat}]: mean alpha (gamma=4) = "
              f"{np.mean([r['acceptance_rate'] for r in rows if r['category'] == cat and r['gamma'] == 4]):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "sim_acceptance_speedup.csv", index=False)
    return df


def e4_kv_positions(cfg, rng):
    import pandas as pd
    regime = CATEGORY_REGIMES["summarization"]
    target = ToyLM(vocab_size=512, order=3, seed=21,
                   sharpness=regime["sharpness"])
    draft = DraftLM(target, fidelity=regime["fidelity"], noise_seed=22)
    rows = []
    for kv_mode in ("truncate", "recompute"):
        for trial in range(cfg["acceptance_trials"]):
            for pid in range(10):
                prompt = rng.integers(0, 512,
                                      size=cfg["kv_prompt_len"]).tolist()
                _seq, st = spec_generate(target, draft, prompt,
                                         cfg["kv_new_tokens"], 4, rng,
                                         kv_mode=kv_mode)
                rows.append({
                    "kv_mode": kv_mode, "trial": trial, "prompt_id": pid,
                    "tokens": st.tokens_generated,
                    "target_positions_per_token":
                        st.target_positions_computed / st.tokens_generated,
                    "draft_positions_per_token":
                        st.draft_positions_computed / st.tokens_generated,
                    "acceptance_rate": st.acceptance_rate,
                })
        sub = [r for r in rows if r["kv_mode"] == kv_mode]
        print(f"  E4[{kv_mode}]: target positions/token = "
              f"{np.mean([r['target_positions_per_token'] for r in sub]):.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "sim_kv_positions.csv", index=False)
    return df


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "experiment_config.yaml")
                         .read_text())["cpu_simulation"]
    rng = np.random.default_rng(20260706)
    t0 = time.perf_counter()
    print("== CPU algorithmic simulation (no GPU in this environment) ==")
    meta = {"platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": ("Algorithmic / distributional results only; no GPU "
                     "wall-clock numbers were measured in this environment.")}
    print("[E1] single-step distributional equivalence")
    e1_single_step(cfg, rng)
    print("[E2] sequence-level distributional equivalence")
    e2_sequence_level(cfg, rng)
    print("[E3] acceptance-rate / speedup sweep")
    e3_acceptance_speedup(cfg, rng)
    print("[E4] KV-cache strategy cost accounting")
    e4_kv_positions(cfg, rng)
    meta["total_wall_s"] = time.perf_counter() - t0
    (RAW / "sim_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"== simulation complete in {meta['total_wall_s']:.1f}s; "
          f"raw results in {RAW} ==")


if __name__ == "__main__":
    main()
