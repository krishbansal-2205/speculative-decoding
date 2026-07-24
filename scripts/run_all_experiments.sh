#!/usr/bin/env bash
# Orchestrates the full experiment matrix and report build, end to end.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=logs/run_log.txt
mkdir -p logs results/raw results/figures results/profiler_traces
exec > >(tee -a "$LOG") 2>&1

echo "=== run_all_experiments $(date -u +%FT%TZ) ==="
python3 - << 'PY'
import shutil, subprocess
print("GPU:", shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True).stdout.strip() or "none")
PY

# The algorithmic (CPU) experiment suite always runs: the report generator
# requires results/raw/sim_* regardless of hardware, and it costs <1 min.
echo "--- [0/6] CPU algorithmic experiment suite (E1-E4) ---"
python3 scripts/run_cpu_simulation.py || echo "WARN: cpu simulation failed"

if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "--- [1/6] baseline + custom speculative arms ---"
  python3 -m src.benchmark_runner || echo "WARN: benchmark_runner failed"
  echo "--- [2/6] vLLM arms ---"
  python3 scripts/run_vllm_spec_decode.py || echo "WARN: vLLM arm failed/skipped"
  echo "--- [3/6] profiling ---"
  python3 scripts/run_profiling.py || echo "WARN: profiling failed"
else
  echo "--- No CUDA device: GPU wall-clock arms skipped ---"
  echo "--- (re-run on CUDA hardware to add the hardware measurements) ---"
fi

echo "--- [4/6] unit tests ---"
if python3 -c "import pytest" 2>/dev/null; then
  python3 -m pytest tests/ -v --tb=short || echo "WARN: some tests failed"
else
  python3 tests/run_offline_tests.py || echo "WARN: some offline tests failed"
fi

echo "--- [5/6] figures ---"
python3 scripts/make_figures.py

echo "--- [6/6] report ---"
python3 report/generate_report.py
echo "=== DONE $(date -u +%FT%TZ) — report at report/Speculative_Decoding_Research_Report.docx ==="
