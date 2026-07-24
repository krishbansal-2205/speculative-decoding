#!/usr/bin/env python3
"""Generate every report figure from results/raw/ into results/figures/
(PNG, 300 DPI).

Two data families are handled:
  * sim_*        — CPU algorithmic simulation results (always present after
                   scripts/run_cpu_simulation.py). These figures show
                   hardware-independent quantities and are footnoted as such.
  * *.jsonl etc. — GPU pipeline results (present after running
                   scripts/run_all_experiments.sh on CUDA hardware). Each
                   GPU figure is generated only when its data exists.

Re-running this script after a GPU run upgrades the figure set in place;
report/generate_report.py embeds whatever exists.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import expected_tokens_per_cycle, theoretical_speedup  # noqa: E402

RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TRACES = ROOT / "results" / "profiler_traces"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
SIM_NOTE = ("CPU algorithmic simulation (hashed n-gram toy LMs); "
            "hardware-independent quantities — no GPU wall-clock measured.")


def _save(fig, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=6.5, color="0.35")
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


# ------------------------- simulation figures ------------------------------ #

def fig_correctness_single_step():
    path = RAW / "sim_single_step.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    fig, axes = plt.subplots(1, len(data), figsize=(13, 3.6), sharey=False)
    for ax, (name, d) in zip(np.atleast_1d(axes), data.items()):
        p = np.array(d["exact_p"])
        emp = np.array(d["empirical_spec"])
        order = np.argsort(p)[::-1][:40]
        x = np.arange(len(order))
        ax.bar(x - 0.2, p[order], width=0.4, label="exact target $p$",
               color="#2266aa")
        ax.bar(x + 0.2, emp[order], width=0.4,
               label="speculative empirical", color="#dd8844")
        ax.set_title(f"{name}\n" + rf"$\alpha$={d['mean_acceptance_prob']:.2f},"
                     f" $\\chi^2$ p={d['spec']['p_value']:.3f},"
                     f" TV={d['spec']['tv_distance']:.4f}", fontsize=9)
        ax.set_xlabel("token (top 40 by $p$)")
        ax.set_xticks([])
    np.atleast_1d(axes)[0].set_ylabel("probability")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(f"Single-step output distribution vs. exact target "
                 f"({data[list(data)[0]]['n_trials']:,} trials per scenario)",
                 y=1.04)
    _save(fig, "fig_correctness_single_step.png", SIM_NOTE)


def fig_correctness_sequence():
    path = RAW / "sim_sequence_level.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    exact = np.array(d["exact_probs"])
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for arm, color, marker in (("spec", "#dd8844", "o"),
                               ("ar_control", "#2266aa", "s")):
        emp = np.array(d[arm]["empirical"])
        lbl = ("speculative decoding" if arm == "spec"
               else "plain autoregressive (control)")
        ax.scatter(exact, emp, s=9, alpha=0.5, color=color, marker=marker,
                   label=f"{lbl}: $\\chi^2$ p={d[arm]['p_value']:.3f}, "
                         f"TV={d[arm]['tv_distance']:.4f}")
    lim = [max(exact.min() * 0.5, 1e-6), exact.max() * 2]
    ax.plot(lim, lim, "k--", lw=1, label="y = x (perfect agreement)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("exact sequence probability (enumerated)")
    ax.set_ylabel("empirical sequence frequency")
    c = d["config"]
    ax.set_title(f"Sequence-level equivalence: all {c['n_outcomes']:,} "
                 f"length-{c['length']} continuations,\n"
                 f"{c['n_trials']:,} trials each arm "
                 f"($\\gamma$={c['gamma']}, draft fidelity "
                 f"{c['draft_fidelity']})", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "fig_correctness_sequence.png", SIM_NOTE)


def _sim_df():
    path = RAW / "sim_acceptance_speedup.csv"
    return pd.read_csv(path) if path.exists() else None


def fig_acceptance_by_category():
    df = _sim_df()
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    sns.violinplot(data=df[df.gamma == 4], x="category", y="acceptance_rate",
                   hue="category", ax=axes[0], cut=0, legend=False,
                   palette="crest")
    axes[0].set_title(r"Acceptance rate $\alpha$ by prompt-category regime "
                      r"($\gamma$=4)")
    axes[0].set_xlabel(""); axes[0].set_ylabel(r"per-run $\alpha$")
    axes[0].tick_params(axis="x", rotation=15)
    sns.lineplot(data=df, x="gamma", y="acceptance_rate", hue="category",
                 errorbar="sd", marker="o", ax=axes[1], palette="crest")
    axes[1].set_title(r"$\alpha$ vs. draft length $\gamma$")
    axes[1].set_xlabel(r"$\gamma$ (draft tokens per cycle)")
    axes[1].set_ylabel(r"$\alpha$")
    _save(fig, "fig_acceptance_by_category.png", SIM_NOTE)


def fig_speedup_vs_gamma():
    df = _sim_df()
    if df is None:
        return
    gammas = sorted(df.gamma.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    palette = sns.color_palette("crest", n_colors=df.category.nunique())
    for color, (cat, sub) in zip(palette, df.groupby("category")):
        alpha = sub[sub.gamma == 4].acceptance_rate.mean()
        meas = sub.groupby("gamma").tokens_per_cycle.agg(["mean", "std"])
        axes[0].errorbar(meas.index, meas["mean"], yerr=meas["std"],
                         marker="o", capsize=3, color=color,
                         label=f"{cat} (measured, $\\alpha$≈{alpha:.2f})")
        theo = [expected_tokens_per_cycle(alpha, g) for g in gammas]
        axes[0].plot(gammas, theo, "--", color=color, alpha=0.7)
    axes[0].plot([], [], "k--", label="theory $(1-\\alpha^{\\gamma+1})/(1-\\alpha)$")
    axes[0].set_xlabel(r"$\gamma$"); axes[0].set_xticks(gammas)
    axes[0].set_ylabel("tokens emitted per verify cycle")
    axes[0].set_title("Measured vs. theoretical tokens per cycle")
    axes[0].legend(fontsize=7.5)

    alpha_mid = df[df.gamma == 4].acceptance_rate.mean()
    for c, style in ((0.05, "-"), (0.1, "--"), (0.2, ":")):
        axes[1].plot(gammas,
                     [theoretical_speedup(alpha_mid, g, c) for g in gammas],
                     style, color="#883355", label=f"cost ratio c={c}")
    axes[1].axhline(1.0, color="0.6", lw=1)
    axes[1].set_xlabel(r"$\gamma$"); axes[1].set_xticks(gammas)
    axes[1].set_ylabel("implied wall-clock speedup")
    axes[1].set_title(f"Implied speedup at measured $\\alpha$={alpha_mid:.2f}\n"
                      "(analytic in draft/target cost ratio c)")
    axes[1].legend(fontsize=8)
    _save(fig, "fig_speedup_vs_gamma.png", SIM_NOTE)


def fig_throughput_proxy():
    df = _sim_df()
    if df is None:
        return
    agg = (df.groupby("gamma").tokens_per_target_pass.agg(["mean", "std"])
             .reset_index())
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = [("baseline\n(AR)", 1.0, 0.0, "#888888")] + [
        (f"spec\n$\\gamma$={int(r.gamma)}", r["mean"], r["std"], "#2266aa")
        for _, r in agg.iterrows()]
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], yerr=[b[2] for b in bars], capsize=3,
           color=[b[3] for b in bars])
    ax.set_xticks(x, [b[0] for b in bars])
    ax.axhline(1.0, color="0.5", lw=1, ls="--")
    ax.set_ylabel("tokens generated per target forward pass")
    ax.set_title("Throughput determinant: tokens per (expensive) target pass\n"
                 "(pooled over categories; hardware-independent)")
    for xi, b in zip(x, bars):
        ax.text(xi, b[1] + 0.06, f"{b[1]:.2f}", ha="center", fontsize=8)
    _save(fig, "fig_throughput_proxy.png", SIM_NOTE)


def fig_kv_strategy():
    path = RAW / "sim_kv_positions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    agg = df.groupby("kv_mode")[["target_positions_per_token",
                                 "draft_positions_per_token"]].agg(
        ["mean", "std"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    modes = ["truncate", "recompute"]
    x = np.arange(len(modes))
    for off, key, color, lbl in ((-0.18, "target_positions_per_token",
                                  "#2266aa", "target model"),
                                 (0.18, "draft_positions_per_token",
                                  "#dd8844", "draft model")):
        means = [agg.loc[m, (key, "mean")] for m in modes]
        stds = [agg.loc[m, (key, "std")] for m in modes]
        ax.bar(x + off, means, 0.36, yerr=stds, capsize=3, color=color,
               label=lbl)
        for xi, m in zip(x + off, means):
            ax.text(xi, m * 1.15, f"{m:.1f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, ["KV truncation\n(rollback to last accepted)",
                      "naive recompute\n(re-encode full prefix)"])
    ax.set_ylabel("token-positions computed per generated token (log)")
    ax.set_title("Cost of KV-cache strategy ($\\gamma$=4, 64-token prompt, "
                 "128 new tokens)")
    ax.legend()
    _save(fig, "fig_kv_strategy.png", SIM_NOTE)


# --------------------------- GPU figures (guarded) -------------------------- #

def _load_jsonl(name):
    path = RAW / name
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows) if rows else None


def fig_gpu_throughput():
    base, spec = _load_jsonl("baseline.jsonl"), _load_jsonl("spec_custom.jsonl")
    if base is None or spec is None:
        return
    rows = [{"arm": "baseline (AR)", "tokens_per_s": v}
            for v in base[base.decoding == "sampling"].tokens_per_s]
    for g, sub in spec.groupby("gamma"):
        rows += [{"arm": f"spec $\\gamma$={int(g)}", "tokens_per_s": v}
                 for v in sub.tokens_per_s]
    for name, lbl in (("vllm_results.json", "vLLM plain"),
                      ("vllm_spec_results.json", "vLLM spec")):
        p = RAW / name
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("tokens_per_s"):
                rows.append({"arm": lbl, "tokens_per_s": d["tokens_per_s"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(data=df, x="arm", y="tokens_per_s", errorbar="sd", ax=ax,
                palette="crest")
    ax.set_ylabel("tokens / s"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.set_title("Measured decoding throughput (GPU)")
    _save(fig, "fig_gpu_throughput.png")


def fig_gpu_latency():
    base, spec = _load_jsonl("baseline.jsonl"), _load_jsonl("spec_custom.jsonl")
    if base is None or spec is None:
        return
    rows = ([{"arm": "baseline", "metric": "TTFT (s)",
              "v": v} for v in base.time_to_first_token_s.dropna()] +
            [{"arm": "baseline", "metric": "inter-token (s)",
              "v": v} for v in base.mean_inter_token_latency_s.dropna()] +
            [{"arm": "speculative", "metric": "TTFT (s)",
              "v": v} for v in spec.time_to_first_token_s.dropna()])
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.boxplot(data=df, x="metric", y="v", hue="arm", ax=ax)
    ax.set_ylabel("seconds"); ax.set_title("Latency profile (GPU)")
    _save(fig, "fig_gpu_latency.png")


def fig_gpu_timeline():
    path = TRACES / "gpu_timeline.json"
    if not path.exists():
        return
    samples = json.loads(path.read_text())
    if not samples:
        return
    t = [s["t_s"] for s in samples]
    u = [s["gpu_util_pct"] for s in samples]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.plot(t, u, color="0.2", lw=1)
    colors = {"draft": "#dd8844", "verify": "#2266aa", "idle": "0.9"}
    prev_t, prev_ph = t[0], samples[0]["phase"]
    for s in samples[1:]:
        ax.axvspan(prev_t, s["t_s"], color=colors.get(prev_ph, "0.9"),
                   alpha=0.25, lw=0)
        prev_t, prev_ph = s["t_s"], s["phase"]
    for ph, c in (("draft", "#dd8844"), ("verify", "#2266aa")):
        ax.axvspan(0, 0, color=c, alpha=0.25, label=f"{ph} phase")
    ax.set_xlabel("time (s)"); ax.set_ylabel("GPU utilization (%)")
    ax.set_ylim(0, 105); ax.legend(loc="lower right")
    ax.set_title("GPU utilization timeline, draft vs. verify phases")
    _save(fig, "fig_gpu_timeline.png")


def fig_gpu_memory():
    base, spec = _load_jsonl("baseline.jsonl"), _load_jsonl("spec_custom.jsonl")
    if base is None or spec is None or base.peak_gpu_mem_mb.dropna().empty:
        return
    rows = [{"arm": "baseline", "peak_mb": v}
            for v in base.peak_gpu_mem_mb.dropna()]
    rows += [{"arm": "speculative", "peak_mb": v}
             for v in spec.peak_gpu_mem_mb.dropna()]
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.barplot(data=df, x="arm", y="peak_mb", errorbar="sd", ax=ax,
                palette="crest")
    ax.set_ylabel("peak VRAM (MB)"); ax.set_title("Peak GPU memory (GPU)")
    _save(fig, "fig_gpu_memory.png")


def main():
    fig_correctness_single_step()
    fig_correctness_sequence()
    fig_acceptance_by_category()
    fig_speedup_vs_gamma()
    fig_throughput_proxy()
    fig_kv_strategy()
    fig_gpu_throughput()
    fig_gpu_latency()
    fig_gpu_timeline()
    fig_gpu_memory()
    print("figure generation complete:", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
