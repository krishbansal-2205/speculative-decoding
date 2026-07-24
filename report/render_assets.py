#!/usr/bin/env python3
"""Render the method equations (matplotlib mathtext -> PNG) and the system
architecture diagram embedded by report/generate_report.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = Path(__file__).resolve().parent.parent / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def render_equations():
    lines = [
        (r"$\mathrm{accept}\ x_i \sim q_i(\cdot)\ \ \mathrm{with\ probability}"
         r"\ \ \min\!\left(1,\ \dfrac{p_i(x_i)}{q_i(x_i)}\right)$"),
        (r"$\mathrm{on\ rejection:}\ \ x_i \sim p'_i(\cdot) ="
         r" \dfrac{\max\left(0,\ p_i(\cdot) - q_i(\cdot)\right)}"
         r"{\sum_{v}\max\left(0,\ p_i(v) - q_i(v)\right)}$"),
        (r"$\mathbb{E}[\mathrm{tokens\ per\ cycle}] ="
         r" \dfrac{1-\alpha^{\gamma+1}}{1-\alpha}\ ,\qquad"
         r" \mathbb{E}[\mathrm{speedup}] ="
         r" \dfrac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.axis("off")
    for i, line in enumerate(lines):
        ax.text(0.02, 0.86 - i * 0.36, line, fontsize=13, va="center")
    fig.savefig(FIG / "fig_method_equations.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def _box(ax, xy, w, h, text, fc):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec="0.25", lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=9)


def _arrow(ax, a, b, text="", color="0.2", curve=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14,
                                 color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={curve}"))
    if text:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.02 + abs(curve) / 3
        ax.text(mx, my, text, ha="center", fontsize=8, color=color)


def render_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    _box(ax, (0.02, 0.62), 0.16, 0.22,
         "Prompt +\naccepted prefix", "#eef2f7")
    _box(ax, (0.26, 0.62), 0.20, 0.26,
         "DRAFT MODEL\n(small Llama)\nproposes $\\gamma$ tokens\nsequentially; keeps\nfull $q_1..q_\\gamma$",
         "#fdebd8")
    _box(ax, (0.26, 0.12), 0.20, 0.22,
         "draft KV cache\n(truncate on\nrollback)", "#fdf3e7")
    _box(ax, (0.55, 0.62), 0.22, 0.26,
         "TARGET MODEL\n(large Llama)\nONE parallel pass\nover $\\gamma$+1 positions\n$\\rightarrow p_1..p_{\\gamma+1}$",
         "#dcebf7")
    _box(ax, (0.55, 0.12), 0.22, 0.22,
         "target KV cache\n(truncate to last\naccepted position)", "#eaf3fb")
    _box(ax, (0.84, 0.60), 0.145, 0.30,
         "REJECTION\nSAMPLER\naccept w.p.\n$\\min(1,p/q)$;\nresidual resample;\nbonus token",
         "#e8f0e4")
    _box(ax, (0.84, 0.12), 0.145, 0.20,
         "emit 1..$\\gamma$+1\ntokens / cycle", "#f2f2f2")

    _arrow(ax, (0.18, 0.74), (0.26, 0.75))
    _arrow(ax, (0.46, 0.75), (0.55, 0.75), r"$\gamma$ drafts + $q$")
    _arrow(ax, (0.77, 0.75), (0.84, 0.75), r"$p_{1..\gamma+1}$")
    _arrow(ax, (0.91, 0.60), (0.91, 0.34))
    _arrow(ax, (0.36, 0.62), (0.36, 0.34))
    _arrow(ax, (0.66, 0.62), (0.66, 0.34))
    _arrow(ax, (0.84, 0.20), (0.10, 0.62), "accepted tokens loop back",
           color="#883355", curve=0.25)
    ax.set_title("Speculative decoding system: draft-propose / parallel-verify "
                 "loop with KV-cache rollback", fontsize=11)
    fig.savefig(FIG / "fig_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render_equations()
    render_architecture()
    print("wrote", FIG / "fig_method_equations.png")
    print("wrote", FIG / "fig_architecture.png")
