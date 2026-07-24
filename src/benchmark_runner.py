"""Benchmark orchestrator: runs the full experiment matrix of Section 4 of
the project spec and writes canonical per-run JSON records to results/raw/.

Matrix (all with >= `trials` repeats):
  * baseline autoregressive: greedy + temperature/top-p sampling
  * custom speculative: gamma in {2,4,6,8,12}
  * custom speculative: kv_mode truncate vs recompute at gamma=4
  * custom speculative: second (cross-validation) model pair if VRAM allows
  * vLLM plain vs vLLM speculative (same prompts and pair)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import torch
import yaml

from .baseline_decoder import generate_baseline
from .metrics import RunMetrics
from .models import CROSS_VALIDATION_PAIR, load_model, load_pair
from .profiler_utils import GPUSampler
from .prompts import load_prompts
from .speculative_decoder import PhaseTracker, generate_speculative

log = logging.getLogger("specdec.bench")
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"


def load_config(path=None) -> dict:
    path = path or REPO_ROOT / "configs" / "experiment_config.yaml"
    return yaml.safe_load(Path(path).read_text())


def _write(record: RunMetrics, tag: str):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"{tag}.jsonl"
    with out.open("a") as fh:
        fh.write(json.dumps(record.to_dict()) + "\n")


def _encode(tok, model, text: str) -> torch.Tensor:
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True,
                                      return_tensors="pt")
    else:
        ids = tok(text, return_tensors="pt").input_ids
    return ids.to(model.device)


def run_baseline_arm(target, tok, prompts, cfg, pair_name: str):
    gen_cfg = cfg["generation"]
    arms = [("sampling", False)] + ([("greedy", True)]
                                    if gen_cfg.get("greedy_arm") else [])
    for decoding, greedy in arms:
        for trial in range(cfg["speculative"]["trials"]):
            torch.manual_seed(cfg["seed"] + trial)
            for p in prompts:
                ids = _encode(tok, target, p["text"])
                tracker = PhaseTracker()
                with GPUSampler(tracker,
                                cfg["profiling"]["pynvml_interval_ms"]) as gs:
                    r = generate_baseline(
                        target, ids, cfg["prompts"]["max_new_tokens"],
                        gen_cfg["temperature"], gen_cfg["top_p"],
                        greedy=greedy, eos_token_id=tok.eos_token_id)
                st = gs.stats()
                peak_mem = (torch.cuda.max_memory_allocated() / 1024 ** 2
                            if torch.cuda.is_available() else None)
                _write(RunMetrics(
                    method="baseline", decoding=decoding, gamma=None,
                    kv_mode=None, model_pair=pair_name,
                    prompt_id=p["prompt_id"], prompt_category=p["category"],
                    trial=trial, tokens_generated=len(r["new_tokens"]),
                    wall_time_s=r["wall_time_s"],
                    tokens_per_s=r["tokens_per_s"],
                    time_to_first_token_s=r["time_to_first_token_s"],
                    mean_inter_token_latency_s=r["mean_inter_token_latency_s"],
                    peak_gpu_mem_mb=peak_mem,
                    mean_gpu_util_pct=st["mean_gpu_util_pct"],
                    peak_gpu_util_pct=st["peak_gpu_util_pct"]), "baseline")
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()


def run_spec_arm(target, draft, tok, prompts, cfg, pair_name: str,
                 gammas=None, kv_modes=("truncate",), tag="spec_custom"):
    gen_cfg = cfg["generation"]
    gammas = gammas or cfg["speculative"]["gammas"]
    for gamma in gammas:
        for kv_mode in kv_modes:
            for trial in range(cfg["speculative"]["trials"]):
                torch.manual_seed(cfg["seed"] + trial)
                for p in prompts:
                    ids = _encode(tok, target, p["text"])
                    tracker = PhaseTracker()
                    with GPUSampler(
                            tracker,
                            cfg["profiling"]["pynvml_interval_ms"]) as gs:
                        r = generate_speculative(
                            target, draft, ids,
                            cfg["prompts"]["max_new_tokens"], gamma=gamma,
                            temperature=gen_cfg["temperature"],
                            top_p=gen_cfg["top_p"], kv_mode=kv_mode,
                            eos_token_id=tok.eos_token_id,
                            phase_tracker=tracker)
                    st = gs.stats()
                    peak_mem = (torch.cuda.max_memory_allocated() / 1024 ** 2
                                if torch.cuda.is_available() else None)
                    _write(RunMetrics(
                        method="spec_custom", decoding="sampling",
                        gamma=gamma, kv_mode=kv_mode, model_pair=pair_name,
                        prompt_id=p["prompt_id"],
                        prompt_category=p["category"], trial=trial,
                        tokens_generated=len(r.new_tokens),
                        wall_time_s=r.wall_time_s,
                        tokens_per_s=r.tokens_per_s,
                        time_to_first_token_s=r.time_to_first_token_s,
                        acceptance_rate=r.acceptance_rate,
                        tokens_per_cycle=r.tokens_per_cycle,
                        verify_cycles=r.verify_cycles,
                        target_positions_computed=r.target_positions_computed,
                        draft_positions_computed=r.draft_positions_computed,
                        peak_gpu_mem_mb=peak_mem,
                        mean_gpu_util_pct=st["mean_gpu_util_pct"],
                        peak_gpu_util_pct=st["peak_gpu_util_pct"]), tag)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()


def run_all(config_path=None):
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(config_path)
    prompts = load_prompts(cfg["prompts"]["source"],
                           cfg["prompts"]["n_per_category"])
    target, draft, tok, pair = load_pair(cfg["models"])
    pair_name = f'{pair["target"]} | {pair["draft"]}'
    log.info("Running with pair: %s (%s)", pair_name, pair["reason"])

    run_baseline_arm(target, tok, prompts, cfg, pair_name)
    run_spec_arm(target, draft, tok, prompts, cfg, pair_name)
    run_spec_arm(target, draft, tok, prompts, cfg, pair_name,
                 gammas=[cfg["speculative"]["kv_comparison_gamma"]],
                 kv_modes=["recompute"], tag="spec_kv_recompute")

    # cross-validation pair (only when the primary pair differs and fits)
    cvt, cvd = CROSS_VALIDATION_PAIR
    if pair["vram_gb"] >= 24 and pair["target"] != cvt:
        try:
            from transformers import AutoTokenizer

            from .models import verify_tokenizer_compatibility
            tok2 = AutoTokenizer.from_pretrained(cvt)
            tok2_d = AutoTokenizer.from_pretrained(cvd)
            verify_tokenizer_compatibility(tok2, tok2_d)
            if tok2.pad_token is None:
                tok2.pad_token = tok2.eos_token
            t2 = load_model(cvt)
            d2 = load_model(cvd)
            run_spec_arm(t2, d2, tok2, prompts, cfg, f"{cvt} | {cvd}",
                         gammas=[cfg["speculative"]["kv_comparison_gamma"]],
                         tag="spec_crossval")
            del t2, d2
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            log.warning("Cross-validation pair skipped: %s", exc)

    log.info("Custom arms complete. Raw results in %s", RAW_DIR)
    return pair


if __name__ == "__main__":
    run_all()
