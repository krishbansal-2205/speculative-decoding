#!/usr/bin/env python3
"""Run the custom speculative decoding arms (gamma sweep + KV-mode comparison)."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark_runner import load_config, run_spec_arm  # noqa: E402
from src.models import load_pair  # noqa: E402
from src.prompts import load_prompts  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    prompts = load_prompts(cfg["prompts"]["source"], cfg["prompts"]["n_per_category"])
    target, draft, tok, pair = load_pair(cfg["models"])
    name = f'{pair["target"]} | {pair["draft"]}'
    run_spec_arm(target, draft, tok, prompts, cfg, name)
    run_spec_arm(target, draft, tok, prompts, cfg, name,
                 gammas=[cfg["speculative"]["kv_comparison_gamma"]],
                 kv_modes=["recompute"], tag="spec_kv_recompute")
