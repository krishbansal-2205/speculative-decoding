#!/usr/bin/env python3
"""Run the vLLM comparison arms: plain serving vs speculative decoding."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.benchmark_runner import load_config  # noqa: E402
from src.models import select_pair  # noqa: E402
from src.prompts import load_prompts  # noqa: E402
from src.vllm_integration import run_vllm_benchmark  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    if not cfg["vllm"]["enabled"]:
        print("vLLM arm disabled in config."); sys.exit(0)
    prompts = load_prompts(cfg["prompts"]["source"], cfg["prompts"]["n_per_category"])
    pair = select_pair(cfg["models"].get("force_pair"))
    common = dict(prompts=prompts,
                  max_new_tokens=cfg["prompts"]["max_new_tokens"],
                  temperature=cfg["generation"]["temperature"],
                  top_p=cfg["generation"]["top_p"],
                  gpu_memory_utilization=cfg["vllm"]["gpu_memory_utilization"])
    r1 = run_vllm_benchmark(pair["target"], None, **common)
    r2 = run_vllm_benchmark(pair["target"], pair["draft"],
                            num_spec_tokens=cfg["vllm"]["num_speculative_tokens"],
                            **common)
    print("plain:", r1, "\nspec:", r2)
