#!/usr/bin/env python3
"""Run only the baseline autoregressive arm (greedy + sampling)."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark_runner import load_config, run_baseline_arm  # noqa: E402
from src.models import load_pair  # noqa: E402
from src.prompts import load_prompts  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    prompts = load_prompts(cfg["prompts"]["source"], cfg["prompts"]["n_per_category"])
    target, _draft, tok, pair = load_pair(cfg["models"])
    run_baseline_arm(target, tok, prompts, cfg, f'{pair["target"]} | {pair["draft"]}')
