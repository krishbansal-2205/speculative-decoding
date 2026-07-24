"""Profiling wrappers: torch.profiler, pynvml GPU sampling, and nsys.

Three complementary views of a speculative-decoding run:

  * torch.profiler — kernel-level CPU/CUDA time and memory, with the
    draft/verify phases delimited by `record_function` ranges emitted
    inside src/speculative_decoder.py. Chrome traces are exported to
    results/profiler_traces/.
  * pynvml sampler — a background thread polling GPU utilization %, memory,
    and power draw every ~50–100 ms, tagging each sample with the phase
    currently active (read from the decoder's PhaseTracker). This feeds the
    GPU-utilization timeline figure.
  * nsys — if NVIDIA Nsight Systems is on PATH, one representative run is
    captured to a .nsys-rep report; otherwise skipped gracefully.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path


# --------------------------------------------------------------------------- #
# torch.profiler
# --------------------------------------------------------------------------- #

@contextlib.contextmanager
def torch_profile(trace_path: str | Path):
    """Profile a block and export a Chrome trace + phase summary table."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True,
                 profile_memory=True, with_stack=False) as prof:
        yield prof
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace_path))


def phase_summary(prof) -> dict:
    """Aggregate CPU/CUDA time (us) and memory under the draft_phase /
    verify_phase record_function ranges."""
    out = {}
    for evt in prof.key_averages():
        if evt.key in ("draft_phase", "verify_phase"):
            cuda_us = getattr(evt, "device_time_total",
                              getattr(evt, "cuda_time_total", 0))
            out[evt.key] = {
                "count": evt.count,
                "cpu_time_total_us": evt.cpu_time_total,
                "cuda_time_total_us": cuda_us,
                "cpu_memory_usage": getattr(evt, "cpu_memory_usage", 0),
                "cuda_memory_usage": getattr(evt, "device_memory_usage",
                                             getattr(evt, "cuda_memory_usage", 0)),
            }
    return out


# --------------------------------------------------------------------------- #
# pynvml sampling thread
# --------------------------------------------------------------------------- #

class GPUSampler:
    """Samples GPU util/mem/power on a background thread, tagging each
    sample with the decoding phase from a PhaseTracker."""

    def __init__(self, phase_tracker, interval_ms: float = 75.0,
                 device_index: int = 0):
        self.tracker = phase_tracker
        self.interval = interval_ms / 1000.0
        self.device_index = device_index
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None

    def __enter__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:  # noqa: BLE001 — no GPU / no pynvml: no-op sampler
            self._nvml = None
            return self
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        nv = self._nvml
        while not self._stop.is_set():
            try:
                util = nv.nvmlDeviceGetUtilizationRates(self._handle)
                mem = nv.nvmlDeviceGetMemoryInfo(self._handle)
                try:
                    power_w = nv.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                except Exception:  # noqa: BLE001
                    power_w = None
                self.samples.append({
                    "t_s": time.perf_counter() - self._t0,
                    "phase": self.tracker.phase,
                    "gpu_util_pct": util.gpu,
                    "mem_util_pct": util.memory,
                    "mem_used_mb": mem.used / 1024 ** 2,
                    "power_w": power_w,
                })
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
        return False

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.samples, indent=1))

    def stats(self) -> dict:
        vals = [s["gpu_util_pct"] for s in self.samples]
        mems = [s["mem_used_mb"] for s in self.samples]
        if not vals:
            return {"mean_gpu_util_pct": None, "peak_gpu_util_pct": None,
                    "peak_mem_mb": None}
        by_phase = {}
        for ph in ("draft", "verify"):
            pv = [s["gpu_util_pct"] for s in self.samples if s["phase"] == ph]
            by_phase[ph] = sum(pv) / len(pv) if pv else None
        return {"mean_gpu_util_pct": sum(vals) / len(vals),
                "peak_gpu_util_pct": max(vals),
                "peak_mem_mb": max(mems),
                "mean_util_by_phase": by_phase}


# --------------------------------------------------------------------------- #
# nsys
# --------------------------------------------------------------------------- #

def nsys_available() -> bool:
    return shutil.which("nsys") is not None


def run_under_nsys(cmd: list[str], report_path: str | Path) -> bool:
    """Run `cmd` under `nsys profile`; returns True on success."""
    if not nsys_available():
        return False
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    full = ["nsys", "profile", "-o", str(report_path.with_suffix("")),
            "--force-overwrite", "true"] + cmd
    try:
        subprocess.run(full, check=True, timeout=1800)
        return True
    except Exception:  # noqa: BLE001
        return False
