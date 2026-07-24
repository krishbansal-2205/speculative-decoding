#!/usr/bin/env python3
"""Build notebooks/exploration.ipynb — a light, CPU-only notebook over the
NumPy reference engine (no GPU, no model downloads).

Note: the previous standalone Colab notebook was removed from the project.
The supported GPU entry point is the repository itself:

    git clone <repo> && cd <repo>
    ./setup_env.sh && source .venv/bin/activate
    huggingface-cli login
    ./scripts/run_all_experiments.sh
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def md(source):
    return {"cell_type": "markdown", "metadata": {},
            "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3",
                                        "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}}}


E = [
    md("""# Exploration: speculative decoding dynamics (NumPy reference)
Interactive exploration of acceptance-rate / speedup dynamics using the
repository's exact NumPy reference engine (`src/numpy_reference.py`).
Runs anywhere — no GPU, no model downloads."""),
    code("""import sys, numpy as np, matplotlib.pyplot as plt
sys.path.insert(0, "..")
from src.numpy_reference import ToyLM, DraftLM, spec_generate, ar_generate
from src.metrics import expected_tokens_per_cycle, theoretical_speedup
rng = np.random.default_rng(0)"""),
    code("""# Acceptance rate as a function of draft fidelity
fids = np.linspace(0.2, 0.98, 9)
alphas = []
target = ToyLM(vocab_size=512, order=3, seed=1, sharpness=2.5)
for f in fids:
    draft = DraftLM(target, fidelity=float(f), noise_seed=7)
    _, st = spec_generate(target, draft, rng.integers(0, 512, 16).tolist(),
                          256, 4, rng)
    alphas.append(st.acceptance_rate)
plt.plot(fids, alphas, "o-"); plt.xlabel("draft fidelity")
plt.ylabel(r"acceptance rate $\alpha$"); plt.grid(alpha=0.3); plt.show()"""),
    code("""# Tokens/cycle vs gamma: measurement vs theory
draft = DraftLM(target, fidelity=0.85, noise_seed=7)
gammas = [1, 2, 4, 6, 8, 12, 16]
meas = []
for g in gammas:
    _, st = spec_generate(target, draft, rng.integers(0, 512, 16).tolist(),
                          512, g, rng)
    meas.append((st.tokens_per_cycle, st.acceptance_rate))
a = np.mean([m[1] for m in meas])
plt.plot(gammas, [m[0] for m in meas], "o-", label="measured")
plt.plot(gammas, [expected_tokens_per_cycle(a, g) for g in gammas], "--",
         label=f"theory at $\\alpha$={a:.2f}")
plt.xlabel(r"$\\gamma$"); plt.ylabel("tokens per verify cycle")
plt.legend(); plt.grid(alpha=0.3); plt.show()"""),
    code("""# Wall-clock speedup landscape over (gamma, cost ratio c)
cs = np.linspace(0.01, 0.4, 40); gs = range(1, 17)
Z = np.array([[theoretical_speedup(a, g, c) for g in gs] for c in cs])
plt.figure(figsize=(7, 4))
plt.imshow(Z, aspect="auto", origin="lower",
           extent=[1, 16, cs[0], cs[-1]], cmap="viridis")
plt.colorbar(label="speedup"); plt.xlabel(r"$\\gamma$")
plt.ylabel("cost ratio c")
plt.title(f"Theoretical speedup at measured $\\alpha$={a:.2f}")
best = np.unravel_index(Z.argmax(), Z.shape)
plt.scatter([list(gs)[best[1]]], [cs[best[0]]], c="red", marker="*", s=120)
plt.show()"""),
]

if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    (NB_DIR / "exploration.ipynb").write_text(json.dumps(notebook(E), indent=1))
    print("wrote", NB_DIR / "exploration.ipynb", f"({len(E)} cells)")
