# Speculative Decoding for Llama Models — End-to-End Research Project

A from-scratch implementation, empirical correctness validation, benchmark
suite, profiler, and self-assembling research report for **speculative
decoding** (Leviathan et al. 2023; Chen et al. 2023) on **Meta Llama**
target/draft pairs, with a **vLLM** comparison arm.

**Primary deliverables**

| Deliverable | Path |
|---|---|
| Final research report (docx, real embedded results) | `report/Speculative_Decoding_Research_Report.docx` |
| All charts (PNG, 300 DPI) | `results/figures/` |

## Quick start

```bash
./setup_env.sh                      # venv + pinned deps (CPU-safe fallback)
source .venv/bin/activate
huggingface-cli login               # Llama repos are gated: accept the license
                                    # on each meta-llama/* model page too
./scripts/run_all_experiments.sh    # full matrix -> figures -> report
```

`run_all_experiments.sh` always runs the pure-NumPy algorithmic
experiment suite first (`scripts/run_cpu_simulation.py`: large-scale
distributional-equivalence proofs against exactly enumerable reference
distributions, the acceptance/speedup sweep, and KV-strategy cost
accounting — the report generator requires these), then auto-detects
hardware:

* **CUDA GPU present** — auto-selects a Llama pair from the VRAM matrix
  below, runs baseline / custom-speculative (γ ∈ {2,4,6,8,12}) /
  KV-strategy / vLLM arms, profiles the draft/verify phases
  (torch.profiler + pynvml + optional nsys), regenerates every figure, and
  rebuilds the report with the GPU numbers included.
* **No GPU** — the GPU arms are skipped and all hardware-dependent metrics
  are reported as *pending GPU execution* — never simulated or fabricated.

## Model pairing matrix (auto-selected from detected VRAM)

| VRAM | Target | Draft | Precision |
|---|---|---|---|
| ≥ 48 GB | `meta-llama/Llama-3.1-70B-Instruct` | `meta-llama/Llama-3.2-3B-Instruct` | 4-bit target (bnb) / bf16 |
| 16–48 GB | `meta-llama/Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.2-1B-Instruct` | fp16 / bf16 |
| 8–16 GB | `meta-llama/Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.2-1B-Instruct` | 4-bit target |
| < 8 GB / CPU | `meta-llama/Llama-3.2-1B-Instruct` | baseline + illustrative simulation only | fp32 |

Tokenizer identity between target and draft is verified programmatically
before any run. Only official `meta-llama/...` Hub repos are used. Tokens
are read from `HF_TOKEN` / the HF login cache and are never hardcoded; a
gated-repo 401/403 produces an actionable message pointing at the exact
model page whose license must be accepted.

## Repository layout

```
configs/experiment_config.yaml   central experiment configuration
src/
  speculative_decoder.py         core engine: draft-propose / single-pass
                                 verify / exact rejection sampling / bonus
                                 tokens / KV rollback (batch=1; see report
                                 §8 for the batched-ragged-cache design)
  kv_cache_utils.py              cache truncation (DynamicCache + legacy)
  baseline_decoder.py            manual AR decoding w/ persistent KV cache
  models.py                      HF auth, VRAM detection, pair selection
  vllm_integration.py            version-adaptive vLLM comparison arm
  profiler_utils.py              torch.profiler / pynvml / nsys wrappers
  metrics.py                     torch-free metrics + theoretical speedup
  numpy_reference.py             exact NumPy reference engine + toy LMs
  benchmark_runner.py            GPU experiment-matrix orchestrator
  prompts.py                     40-prompt benchmark set (+ dolly loader)
scripts/
  run_all_experiments.sh         one-command full pipeline
  run_baseline.py / run_custom_spec_decode.py / run_vllm_spec_decode.py
  run_profiling.py               phase traces + GPU timeline + nsys
  run_cpu_simulation.py          CPU algorithmic experiment suite (E1–E4)
  make_figures.py                all report figures from results/raw/
tests/                           pytest suite + pytest-free offline runner
notebooks/                       exploration notebook (NumPy engine, CPU-only)
report/generate_report.py        python-docx report assembler (data-driven)
results/{raw,figures,profiler_traces}
logs/run_log.txt
```

## Reproducing individual pieces

```bash
python3 scripts/run_cpu_simulation.py      # E1–E4 algorithmic experiments
python3 scripts/run_baseline.py            # GPU: baseline arm only
python3 scripts/run_custom_spec_decode.py  # GPU: speculative arms
python3 scripts/run_vllm_spec_decode.py    # GPU: vLLM plain vs speculative
python3 scripts/run_profiling.py           # GPU: traces + utilization timeline
python3 scripts/make_figures.py            # regenerate all figures
python3 report/generate_report.py          # rebuild the docx from raw data
python3 -m pytest tests/ -v                # full test suite (torch tests
                                           # skip cleanly without torch;
                                           # add -m "not slow" to skip the
                                           # 5,000-trial statistical test)
python3 tests/run_offline_tests.py         # pytest-free fallback runner
```

Every number in the report traces to a file in `results/raw/`; re-running
the pipeline on different hardware and rebuilding the report updates all
figures and tables without manual editing.

## Correctness guarantees (tested)

* Rejection-sampling math: acceptance probabilities clamped to [0,1];
  residual distributions are valid and zero wherever q ≥ p.
* KV rollback: a truncated cache reproduces fresh-forward logits to
  numerical tolerance (`tests/test_kv_cache_utils.py`).
* Greedy speculative output is token-identical to greedy baseline output;
  truncate/recompute KV modes agree exactly.
* Distributional equivalence: 200k-trial single-step and 150k-trial
  full-sequence chi-squared tests against exactly enumerated target
  distributions (report §7), plus a 5,000-trial two-sample test on tiny
  random-weight Llama-architecture models in the torch test suite.

## Environment notes

Developed and validated in a sandbox without GPU or network egress: the
PyTorch/vLLM code paths are exercised by the test suite on any torch-capable
machine, the algorithmic results shipped in the report were produced by the
NumPy engine, and the GPU pipeline is designed to slot its measurements into
the same figures/report on first run. If a network policy blocks
downloads, see your proxy's `x-deny-reason` header and allow-list
`pypi.org` / `huggingface.co`.
