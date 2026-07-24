#!/usr/bin/env python3
"""Profiling run: torch.profiler traces of the draft/verify phases, pynvml
GPU-utilization timeline (phase-tagged), and an optional nsys capture.

Pass --nsys-child to run only the workload (used when re-invoked under nsys).
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from src.benchmark_runner import _encode, load_config  # noqa: E402
from src.models import load_pair  # noqa: E402
from src.profiler_utils import (GPUSampler, nsys_available, phase_summary,  # noqa: E402
                                run_under_nsys, torch_profile)
from src.prompts import load_prompts  # noqa: E402
from src.speculative_decoder import PhaseTracker, generate_speculative  # noqa: E402

TRACE_DIR = Path(__file__).resolve().parent.parent / "results" / "profiler_traces"


def workload(target, draft, tok, cfg, prompt_text, tracker):
    ids = _encode(tok, target, prompt_text)
    return generate_speculative(
        target, draft, ids, cfg["prompts"]["max_new_tokens"],
        gamma=cfg["speculative"]["kv_comparison_gamma"],
        temperature=cfg["generation"]["temperature"],
        top_p=cfg["generation"]["top_p"], eos_token_id=tok.eos_token_id,
        phase_tracker=tracker)


def main():
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    prompts = load_prompts(cfg["prompts"]["source"], 2)
    target, draft, tok, _pair = load_pair(cfg["models"])
    text = prompts[len(prompts) // 2]["text"]
    TRACE_DIR.mkdir(parents=True, exist_ok=True)

    # warmup (CUDA context, kernels)
    workload(target, draft, tok, cfg, text, PhaseTracker())

    # 1) torch.profiler with phase ranges
    tracker = PhaseTracker()
    with torch_profile(TRACE_DIR / "spec_decode_trace.json") as prof:
        workload(target, draft, tok, cfg, text, tracker)
    summary = phase_summary(prof)
    (TRACE_DIR / "phase_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # 2) pynvml timeline (separate un-profiled run for clean utilization)
    tracker = PhaseTracker()
    with GPUSampler(tracker, cfg["profiling"]["pynvml_interval_ms"]) as gs:
        workload(target, draft, tok, cfg, text, tracker)
    gs.save(TRACE_DIR / "gpu_timeline.json")
    (TRACE_DIR / "gpu_timeline_phases.json").write_text(
        json.dumps(tracker.history))
    print("pynvml samples:", len(gs.samples), gs.stats())

    # 3) nsys (optional)
    if "--nsys-child" in sys.argv:
        return
    if cfg["profiling"].get("nsys") != "off" and nsys_available():
        ok = run_under_nsys(
            [sys.executable, __file__, "--nsys-child"],
            TRACE_DIR / "spec_decode.nsys-rep")
        print("nsys capture:", "ok" if ok else "failed/skipped")
    else:
        print("nsys not available — skipped (noted as environment limitation).")


if __name__ == "__main__":
    main()
