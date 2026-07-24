"""vLLM comparison arm: the same Llama target/draft pair served by a
production inference engine, with and without speculative decoding.

vLLM's speculative-decoding API surface has changed repeatedly across
versions (`speculative_model=` kwarg -> `speculative_config` dict ->
`SpeculativeConfig` object), so this module *inspects the installed
version at runtime* and adapts rather than assuming a fixed signature.
If vLLM is missing or fails to initialize (common on some driver/GPU
combinations), the benchmark arm is skipped gracefully and the reason is
logged — the rest of the pipeline still completes.
"""

from __future__ import annotations

import inspect
import json
import logging
import time
from pathlib import Path

log = logging.getLogger("specdec.vllm")


def vllm_version() -> str | None:
    try:
        import vllm
        return getattr(vllm, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return None


def _build_llm(target_repo: str, draft_repo: str | None, num_spec_tokens: int,
               gpu_memory_utilization: float):
    """Construct a vllm.LLM, adapting to the installed API."""
    from vllm import LLM

    params = inspect.signature(LLM.__init__).parameters
    kwargs = {"model": target_repo,
              "gpu_memory_utilization": gpu_memory_utilization,
              "disable_log_stats": False}
    kwargs = {k: v for k, v in kwargs.items() if k in params or k == "model"}

    if draft_repo is not None:
        if "speculative_config" in params:
            # >= 0.8 style: a plain dict is accepted
            kwargs["speculative_config"] = {
                "model": draft_repo,
                "num_speculative_tokens": num_spec_tokens,
                "method": "draft_model"}
        else:
            # <= 0.7 style: `speculative_model` / `num_speculative_tokens`
            # are EngineArgs fields forwarded through LLM.__init__'s
            # **kwargs, so they do NOT appear in inspect.signature() —
            # checking the signature for them (as this module previously
            # did) wrongly concluded speculative decoding was unsupported
            # and silently skipped the arm on every 0.6.x install.
            kwargs["speculative_model"] = draft_repo
            kwargs["num_speculative_tokens"] = num_spec_tokens
    try:
        return LLM(**kwargs)
    except TypeError as exc:
        raise RuntimeError(
            "Installed vLLM rejected the speculative decoding arguments; "
            f"inspect `LLM.__init__` / EngineArgs of vllm=={vllm_version()}."
        ) from exc


def _extract_spec_metrics(outputs, llm) -> dict:
    """Best-effort capture of vLLM's own speculative metrics (acceptance
    rate etc.) across versions; returns {} when unavailable."""
    metrics = {}
    try:
        for out in outputs:
            m = getattr(out, "metrics", None)
            if m is not None and hasattr(m, "spec_token_acceptance_counts"):
                counts = m.spec_token_acceptance_counts
                if counts:
                    metrics.setdefault("acceptance_counts", []).append(counts)
    except Exception:  # noqa: BLE001
        pass
    try:  # engine-level aggregated stats (older versions)
        stats = llm.llm_engine.get_metrics()  # may not exist
        metrics["engine_metrics"] = str(stats)[:2000]
    except Exception:  # noqa: BLE001
        pass
    return metrics


def run_vllm_benchmark(target_repo: str, draft_repo: str | None,
                       prompts: list[dict], max_new_tokens: int,
                       temperature: float, top_p: float,
                       num_spec_tokens: int = 4,
                       gpu_memory_utilization: float = 0.85,
                       out_dir: str | Path = "results/raw") -> dict | None:
    """Run one vLLM arm ('vllm' plain if draft_repo is None, else
    'vllm_spec'). Returns the summary dict, or None if vLLM unavailable."""
    ver = vllm_version()
    if ver is None:
        log.warning("vLLM not installed — skipping this comparison arm.")
        return None
    method = "vllm_spec" if draft_repo else "vllm"
    llm = None
    try:
        from vllm import SamplingParams
        llm = _build_llm(target_repo, draft_repo, num_spec_tokens,
                         gpu_memory_utilization)
        sp = SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_new_tokens)
        texts = [p["text"] for p in prompts]
        t0 = time.perf_counter()
        outputs = llm.generate(texts, sp)
        wall = time.perf_counter() - t0
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        result = {
            "method": method,
            "vllm_version": ver,
            "model_pair": f"{target_repo} | {draft_repo}",
            "num_speculative_tokens": num_spec_tokens if draft_repo else None,
            "prompts": len(prompts),
            "total_new_tokens": total_tokens,
            "wall_time_s": wall,
            "tokens_per_s": total_tokens / wall if wall > 0 else None,
            "vllm_native_metrics": _extract_spec_metrics(outputs, llm),
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{method}_results.json").write_text(
            json.dumps(result, indent=2))
        return result
    except Exception as exc:  # noqa: BLE001
        log.error("vLLM arm '%s' failed and was skipped: %s", method, exc)
        return {"method": method, "skipped": True, "reason": str(exc)[:1000],
                "vllm_version": ver}
    finally:
        if llm is not None:
            del llm
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
