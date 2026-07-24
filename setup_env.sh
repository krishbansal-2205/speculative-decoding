#!/usr/bin/env bash
# Environment bootstrap: venv + pinned dependencies + hardware report.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "== GPU detected =="; nvidia-smi
  pip install -r requirements.txt
else
  echo "== No GPU detected: installing CPU-only stack (vllm skipped) =="
  grep -vE '^(vllm|bitsandbytes|nvidia-ml-py)' requirements.txt > /tmp/req_cpu.txt
  pip install -r /tmp/req_cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
fi

echo "== HF auth status =="
huggingface-cli whoami || echo "Not logged in. Run: huggingface-cli login (and accept the Llama license on each meta-llama/* model page)."
echo "Setup complete. Activate with: source .venv/bin/activate"
