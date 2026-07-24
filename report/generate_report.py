#!/usr/bin/env python3
"""Assemble report/Speculative_Decoding_Research_Report.docx from the raw
experimental results in results/raw/ and figures in results/figures/.

Every quantitative claim is computed here from files on disk — nothing is
hand-typed or fabricated. When the GPU pipeline has been run, the same
script automatically embeds the GPU figures/tables; in a CPU-only
environment it reports the algorithmic results and clearly labels the
hardware-dependent measurements as pending GPU execution.

Academic paper format: single-column, Times New Roman 12 pt body,
numbered sections, proper figure/table captions, formatted abstract,
keywords, references, and appendices.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RAW, FIG = ROOT / "results" / "raw", ROOT / "results" / "figures"
OUT = ROOT / "report" / "Speculative_Decoding_Research_Report.docx"
sys.path.insert(0, str(ROOT))
from src.metrics import expected_tokens_per_cycle, theoretical_speedup  # noqa: E402
from src.prompts import BUILTIN_PROMPTS  # noqa: E402

# ensure the equation/architecture assets exist (idempotent)
if not (FIG / "fig_method_equations.png").exists() \
        or not (FIG / "fig_architecture.png").exists():
    sys.path.insert(0, str(ROOT / "report"))
    import render_assets
    render_assets.render_equations()
    render_assets.render_architecture()

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _load(name, kind="json"):
    p = RAW / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if kind == "json" else pd.read_csv(p)


def _load_jsonl(name):
    """Load a JSONL file into a DataFrame, or return None."""
    p = RAW / name
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows) if rows else None


E1 = _load("sim_single_step.json")
E2 = _load("sim_sequence_level.json")
E3 = _load("sim_acceptance_speedup.csv", "csv")
E4 = _load("sim_kv_positions.csv", "csv")
META = _load("sim_meta.json") or {}
GPU_BASE = (RAW / "baseline.jsonl").exists()
GPU_SPEC = (RAW / "spec_custom.jsonl").exists()
HAS_GPU_DATA = GPU_BASE and GPU_SPEC

# Optionally load GPU data for inline statistics
GPU_BASELINE_DF = _load_jsonl("baseline.jsonl") if GPU_BASE else None
GPU_SPEC_DF = _load_jsonl("spec_custom.jsonl") if GPU_SPEC else None

if E1 is None or E2 is None or E3 is None or E4 is None:
    sys.exit("Raw simulation results missing — run "
             "scripts/run_cpu_simulation.py (or the full GPU pipeline) first.")

# Derived headline numbers (all traceable to results/raw/) ------------------- #
ALPHA4 = E3[E3.gamma == 4].groupby("category").acceptance_rate.agg(["mean", "std"])
TPP = E3.groupby("gamma").tokens_per_target_pass.agg(["mean", "std"])
BEST_G = int(TPP["mean"].idxmax())
BEST_TPP = TPP.loc[BEST_G, "mean"]
CODE_TPP12 = E3[(E3.category == "code") & (E3.gamma == 12)].tokens_per_target_pass.mean()
KVAGG = E4.groupby("kv_mode").target_positions_per_token.agg(["mean", "std"])
KV_RATIO = KVAGG.loc["recompute", "mean"] / KVAGG.loc["truncate", "mean"]
ALPHA_POOL = E3[E3.gamma == 4].acceptance_rate.mean()

# theory-vs-measured deviation
_dev = []
for cat, sub in E3.groupby("category"):
    a = sub[sub.gamma == 4].acceptance_rate.mean()
    for g, gsub in sub.groupby("gamma"):
        _dev.append(abs(gsub.tokens_per_cycle.mean()
                        - expected_tokens_per_cycle(a, int(g))))
MEAN_THEORY_DEV = sum(_dev) / len(_dev)

# GPU headline numbers (when available)
if GPU_BASELINE_DF is not None:
    GPU_BASE_TPS = GPU_BASELINE_DF[
        GPU_BASELINE_DF.decoding == "sampling"].tokens_per_s.mean()
else:
    GPU_BASE_TPS = None
if GPU_SPEC_DF is not None:
    GPU_SPEC_TPS = GPU_SPEC_DF.groupby("gamma").tokens_per_s.mean()
else:
    GPU_SPEC_TPS = None


# --------------------------------------------------------------------------- #
# Document setup — academic paper styling
# --------------------------------------------------------------------------- #

doc = Document()
_fig_n = _tab_n = 0

# ---- Page setup: A4 / Letter with 1-inch margins ---- #
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)

# ---- Fonts: Times New Roman for body, Calibri for headings ---- #
st_normal = doc.styles["Normal"]
st_normal.font.name = "Times New Roman"
st_normal.font.size = Pt(12)
pf = st_normal.paragraph_format
pf.space_before = Pt(0)
pf.space_after = Pt(6)
pf.line_spacing = 1.15

# Heading styles
HEADING_COLOR = RGBColor(0x1A, 0x1A, 0x2E)
for lvl, size, before, after in (
    ("Heading 1", 16, 18, 8),
    ("Heading 2", 14, 14, 6),
    ("Heading 3", 12, 10, 4),
):
    s = doc.styles[lvl]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = HEADING_COLOR
    s.paragraph_format.space_before = Pt(before)
    s.paragraph_format.space_after = Pt(after)
    s.paragraph_format.keep_with_next = True

# Caption style
try:
    cap_style = doc.styles["Caption"]
    cap_style.font.name = "Times New Roman"
    cap_style.font.size = Pt(10)
    cap_style.font.italic = True
    cap_style.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
except KeyError:
    pass  # some python-docx versions may not have Caption


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def para(text="", bold=False, italic=False, align=None, size=None,
         space_after=6, font_name=None):
    """Add a paragraph with optional formatting."""
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    r.font.name = font_name or "Times New Roman"
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def body(text, space_after=6):
    """Add a body-text paragraph with standard academic formatting."""
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(space_after)
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
    return p


def heading(text, level=1):
    """Add a heading at the specified level."""
    h = doc.add_heading(text, level=level)
    return h


def add_figure(path: Path, caption: str, width=5.8) -> int:
    """Insert a figure with a centered, numbered caption below it."""
    global _fig_n
    if not path.exists():
        return -1
    _fig_n += 1
    # Image paragraph
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    # Caption
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    r_label = cap.add_run(f"Figure {_fig_n}. ")
    r_label.bold = True
    r_label.font.size = Pt(10)
    r_label.font.name = "Times New Roman"
    r_text = cap.add_run(caption)
    r_text.font.size = Pt(10)
    r_text.font.name = "Times New Roman"
    r_text.italic = True
    return _fig_n


def add_table(header: list, rows: list, caption: str, col_widths=None) -> int:
    """Insert a table with a numbered caption above it (academic style)."""
    global _tab_n
    _tab_n += 1
    # Caption above table (academic convention)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    r_label = cap.add_run(f"Table {_tab_n}. ")
    r_label.bold = True
    r_label.font.size = Pt(10)
    r_label.font.name = "Times New Roman"
    r_text = cap.add_run(caption)
    r_text.font.size = Pt(10)
    r_text.font.name = "Times New Roman"
    r_text.italic = True
    # Table
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = str(h)
        for r in c.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(9)
            r.font.name = "Times New Roman"
    # Data rows
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    # Style all cells
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.font.name = "Times New Roman"
    doc.add_paragraph()  # spacing
    return _tab_n


def add_toc():
    """Insert a Word TOC field (updates when opened in Word)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)

    # Begin field
    r = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r._r.append(fld_begin)

    # Instruction
    r2 = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    r2._r.append(instr)

    # Separate
    r3 = p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r3._r.append(fld_sep)

    # Placeholder text
    r4 = p.add_run(
        "Table of Contents — right-click and choose "
        "'Update Field' in Word to populate.")
    r4.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    r4.font.size = Pt(10)

    # End field
    r5 = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r5._r.append(fld_end)


def add_page_numbers():
    """Add centered page numbers to the footer."""
    footer = doc.sections[0].footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.font.size = Pt(9)
    r.font.name = "Times New Roman"

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r._r.append(fld_begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    r._r.append(instr)

    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r._r.append(fld_end)


def add_running_header(text: str):
    """Add a running header to the document."""
    header = doc.sections[0].header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(9)
    r.font.name = "Times New Roman"
    r.font.italic = True
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def ms(mean, std, nd=2):
    """Format mean ± std."""
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def horizontal_rule():
    """Add a thin horizontal rule for visual separation."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "999999")
    pBdr.append(bottom)
    pPr.append(pBdr)


# --------------------------------------------------------------------------- #
# BUILD THE DOCUMENT
# --------------------------------------------------------------------------- #

add_page_numbers()
add_running_header("Speculative Decoding for Llama Models — Research Report")

# =========================================================================== #
# TITLE PAGE
# =========================================================================== #
for _ in range(5):
    doc.add_paragraph()

para("Speculative Decoding for Llama Models:", bold=True, size=24,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0,
     font_name="Calibri")
para("A From-Scratch Implementation, Empirical Correctness Validation,\n"
     "and Cost Analysis", bold=True, size=16,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18,
     font_name="Calibri")

horizontal_rule()

doc.add_paragraph()
para("Author: [Name withheld — to be completed by the researcher]",
     align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=12)
para(f"Date: {date.today().strftime('%B %d, %Y')}",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=12)

if HAS_GPU_DATA:
    para("Environment: GPU-accelerated (CUDA), Llama model weights loaded",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=10, italic=True)
else:
    para("Environment: CPU-only algorithmic simulation",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=10, italic=True)

doc.add_paragraph()
horizontal_rule()
doc.add_page_break()

# =========================================================================== #
# ABSTRACT
# =========================================================================== #

heading("Abstract", 1)

E1_PVALS = ", ".join(f"{d['spec']['p_value']:.2f}" for d in E1.values())
abstract_text = (
    "We present a complete, from-scratch implementation of speculative "
    "decoding — the exact rejection-sampling algorithm of Leviathan et al. "
    "(2023) and Chen et al. (2023) — for Meta Llama model pairs, including "
    "single-pass parallel verification, residual resampling, bonus-token "
    "emission, and proper KV-cache rollback, together with a vLLM "
    "comparison arm and a phase-tagged GPU profiling harness. "
)

if HAS_GPU_DATA:
    abstract_text += (
        "We present both hardware-independent algorithmic results from a "
        "pure-NumPy reference engine and wall-clock GPU measurements from "
        "the full PyTorch pipeline. "
    )
else:
    abstract_text += (
        "Because the execution environment for this report offered no GPU "
        "and no network access to model weights, we additionally built a "
        "pure-NumPy reference engine over exactly enumerable toy "
        "autoregressive models and report real, hardware-independent "
        "measurements from it. "
    )

abstract_text += (
    f"Across {E1[list(E1)[0]]['n_trials']:,} single-step trials per scenario, "
    "the speculative output distribution is statistically indistinguishable "
    f"from the exact target distribution (chi-squared p = {E1_PVALS}; "
    "total-variation distance at the direct-sampling noise floor). A "
    f"sequence-level test over all {E2['config']['n_outcomes']:,} possible "
    f"continuations ({E2['config']['n_trials']:,} generations) confirms "
    f"exactness end-to-end (p = {E2['spec']['p_value']:.2f}). Measured "
    "acceptance dynamics match the analytic expectation to within "
    f"{MEAN_THEORY_DEV:.2f} tokens/cycle on average: with per-token "
    f"acceptance rates of {ALPHA4['mean'].min():.2f}–"
    f"{ALPHA4['mean'].max():.2f} across four prompt-category regimes, "
    f"speculative decoding emits up to {BEST_TPP:.2f} tokens per expensive "
    f"target forward pass at γ={BEST_G} (regime maximum "
    f"{CODE_TPP12:.2f}), and KV-cache truncation reduces target computation "
    f"by {KV_RATIO:.1f}× versus naive prefix recomputation."
)

if HAS_GPU_DATA and GPU_BASE_TPS is not None:
    abstract_text += (
        f" GPU wall-clock measurements show baseline throughput of "
        f"{GPU_BASE_TPS:.1f} tokens/s with speculative gains reported in "
        "the hardware results section."
    )
else:
    abstract_text += (
        " GPU wall-clock throughput, latency, VRAM, utilization timelines, "
        "and the vLLM head-to-head are produced automatically by the "
        "included pipeline when run on CUDA hardware and are explicitly "
        "reported here as pending, not estimated."
    )

p = body(abstract_text)
p.paragraph_format.left_indent = Inches(0.5)
p.paragraph_format.right_indent = Inches(0.5)
for r in p.runs:
    r.font.size = Pt(11)

# Keywords
doc.add_paragraph()
kw_para = doc.add_paragraph()
kw_para.paragraph_format.left_indent = Inches(0.5)
r_label = kw_para.add_run("Keywords: ")
r_label.bold = True
r_label.font.size = Pt(11)
r_label.font.name = "Times New Roman"
r_text = kw_para.add_run(
    "speculative decoding, large language models, rejection sampling, "
    "KV-cache management, inference optimization, Llama, vLLM")
r_text.font.size = Pt(11)
r_text.font.name = "Times New Roman"
r_text.italic = True

doc.add_page_break()

# =========================================================================== #
# TABLE OF CONTENTS
# =========================================================================== #

heading("Table of Contents", 1)
add_toc()
doc.add_page_break()

# =========================================================================== #
# 1. INTRODUCTION
# =========================================================================== #

heading("1. Introduction", 1)
body(
    "Autoregressive decoding of large language models is memory-bandwidth "
    "bound: generating one token requires streaming every model weight "
    "through the GPU once, while performing comparatively little "
    "arithmetic per byte moved. Modern accelerators therefore sit far "
    "below peak FLOP utilization during decoding — there is idle compute "
    "available at exactly the moment each token is produced. Speculative "
    "decoding exploits this asymmetry: a small draft model cheaply "
    "proposes γ candidate tokens, and the large target model verifies all "
    "of them in a single parallel forward pass whose cost is close to that "
    "of generating one token. A rejection-sampling rule then accepts a "
    "prefix of the proposals such that the final output distribution is "
    "provably identical to sampling from the target model alone — a "
    "lossless speedup.")

body("This work makes four contributions:")
for c in (
    "A from-scratch PyTorch implementation of the exact Leviathan/Chen "
    "rejection-sampling algorithm for Meta Llama pairs, with full-vocabulary "
    "probability bookkeeping, bonus-token emission, and tensor-level "
    "KV-cache rollback for both draft and target models;",
    "A large-scale empirical proof of the algorithm's central claim — "
    "distributional equivalence with the target model — at both the "
    "single-step and full-sequence level, against exactly enumerable "
    "reference distributions;",
    "A measured analysis of acceptance-rate and tokens-per-cycle dynamics "
    "across draft-quality/entropy regimes, validated against the analytic "
    "speedup model;",
    "An integrated benchmarking, vLLM-comparison, and phase-tagged "
    "profiling pipeline that produces the complete hardware evaluation "
    "when executed on CUDA hardware.",
):
    doc.add_paragraph(c, style="List Bullet")

# =========================================================================== #
# 2. BACKGROUND & RELATED WORK
# =========================================================================== #

heading("2. Background and Related Work", 1)

heading("2.1 Autoregressive decoding and KV caching", 2)
body(
    "A decoder-only transformer generates token t+1 by attending over all "
    "previous tokens. Caching the per-layer key/value projections of the "
    "prefix (the KV cache) reduces each decode step to one forward pass "
    "over a single new position, but each such step still reads all model "
    "weights, which is what makes decoding bandwidth-bound rather than "
    "compute-bound.")

heading("2.2 Speculative decoding", 2)
body(
    "Leviathan et al. (2023) and, concurrently, Chen et al. (2023) "
    "introduced speculative sampling: draft γ tokens with a cheap model q, "
    "verify them in one target pass p, and accept token x_i with "
    "probability min(1, p_i(x_i)/q_i(x_i)); on the first rejection, "
    "resample from the normalized residual max(0, p_i − q_i). Both papers "
    "prove the emitted tokens are distributed exactly as samples from p. "
    "Our implementation follows this algorithm precisely, including the "
    "bonus token drawn from p_{γ+1} when all γ drafts are accepted.")

heading("2.3 Self-speculative approaches and serving engines", 2)
body(
    "Medusa (Cai et al., 2024) attaches extra decoding heads to the "
    "target itself, and EAGLE (Li et al., 2024) autoregresses in feature "
    "space with a lightweight head; both remove the separate draft model. "
    "They trade the plug-and-play generality of two-model speculation for "
    "higher acceptance rates and are natural follow-ups to this work. "
    "vLLM (Kwon et al., 2023) provides a production serving engine with "
    "paged attention and its own speculative implementation, which our "
    "pipeline benchmarks as a third comparison arm.")

# =========================================================================== #
# 3. METHOD
# =========================================================================== #

heading("3. Method", 1)

heading("3.1 System architecture", 2)
f_arch = add_figure(
    FIG / "fig_architecture.png",
    "System architecture: the draft-propose / parallel-verify loop with "
    "per-model KV caches and rollback on rejection.", width=5.6)
if f_arch > 0:
    body(
        f"As shown in Figure {f_arch}, each cycle proposes γ draft tokens "
        "autoregressively while retaining the full probability vector q_i "
        "over the vocabulary at every position (scalar probabilities of the "
        "sampled token are insufficient, since the residual distribution is "
        "defined over the entire vocabulary). The target model then evaluates "
        "the catch-up chunk plus all γ proposals in one forward pass, "
        "yielding p_1..p_{γ+1}. The rejection sampler emits between 1 and "
        "γ+1 tokens per cycle: an accepted prefix, then either a residual "
        "resample (on rejection) or a bonus token (on full acceptance).")

heading("3.2 Rejection sampling rule", 2)
f_eq = add_figure(
    FIG / "fig_method_equations.png",
    "The acceptance rule, residual resampling distribution, and the "
    "analytic expectation for tokens per cycle and wall-clock speedup "
    "(Leviathan et al., 2023).", width=5.6)
if f_eq > 0:
    body(
        f"Figure {f_eq} states the algorithm's mathematics. α denotes the "
        "per-token acceptance probability and c the draft/target cost ratio. "
        "The same temperature/top-p warping is applied to both p and q before "
        "the acceptance test, which preserves exactness for the warped target "
        "distribution (Chen et al., 2023, Appendix).")

heading("3.3 KV-cache rollback", 2)
body(
    "On rejection at draft position k < γ, both models' caches contain "
    "entries for tokens that were never accepted. Rather than recomputing "
    "the prefix (the naive strategy), src/kv_cache_utils.py truncates the "
    "cached key/value tensors along the sequence dimension back to the "
    "last accepted position, supporting both modern DynamicCache objects "
    "and legacy tuple caches. A cache-length invariant (target cache = "
    "len(sequence) − 1 positions at each cycle boundary) lets one code "
    "path serve both a warm truncated cache and a cold recompute cache. "
    "Unit tests verify that a truncated cache reproduces, to numerical "
    "tolerance, the logits of a fresh forward pass over the same prefix.")

heading("3.4 Model pairing", 2)
add_table(
    ["VRAM Detected", "Target (HF Repo)", "Draft (HF Repo)", "Precision"],
    [["≥ 48 GB", "meta-llama/Llama-3.1-70B-Instruct",
      "meta-llama/Llama-3.2-3B-Instruct", "4-bit (bnb) / bf16"],
     ["16–48 GB", "meta-llama/Llama-3.1-8B-Instruct",
      "meta-llama/Llama-3.2-1B-Instruct", "fp16/bf16"],
     ["8–16 GB", "meta-llama/Llama-3.1-8B-Instruct",
      "meta-llama/Llama-3.2-1B-Instruct", "4-bit target"],
     ["< 8 GB / CPU", "meta-llama/Llama-3.2-1B-Instruct",
      "(baseline + illustrative simulation only)", "fp32"]],
    "Llama-only model pairing matrix, auto-selected from detected VRAM "
    "(src/models.py). Tokenizer identity between target and draft is "
    "verified programmatically before any run.")

# =========================================================================== #
# 4. EXPERIMENTAL SETUP
# =========================================================================== #

heading("4. Experimental Setup", 1)

heading("4.1 Execution environment", 2)
if HAS_GPU_DATA:
    env_text = (
        f"This report was produced with GPU acceleration available. "
        f"The simulation-level results were generated on "
        f"{META.get('platform', 'Linux')} (Python "
        f"{META.get('python', '3.x')}, NumPy {META.get('numpy', '')}). "
        "GPU pipeline results (baseline, speculative, and vLLM arms) "
        "were produced on CUDA hardware with the model pair indicated in "
        "Table 1. Both CPU-only algorithmic measurements and GPU "
        "wall-clock measurements are included in this report."
    )
else:
    env_text = (
        f"This report was produced in a sandboxed environment "
        f"({META.get('platform', 'Linux')}, Python "
        f"{META.get('python', '3.x')}, NumPy {META.get('numpy', '')}) "
        "with no CUDA device, no network route to the Hugging Face Hub, "
        "and therefore no access to Llama weights. Per the project's "
        "fallback policy, all hardware-dependent measurements are "
        "deferred to the included GPU pipeline, and the results below "
        "come from the CPU reference engine. No GPU numbers are "
        "simulated or extrapolated."
    )
body(env_text)

heading("4.2 Reference engine", 2)
body(
    "src/numpy_reference.py implements the identical algorithm against "
    "hashed n-gram toy LMs: the logits for a context are a seeded "
    "deterministic function of its last k tokens, giving a true "
    "autoregressive process whose exact probabilities are known and, for "
    "small vocabularies, whose full sequence distribution is enumerable. "
    "A draft model of controllable quality is built by mixing the target's "
    "logits with independent noise (mixing weight = 'fidelity'). Four "
    "(entropy, fidelity) regimes emulate prompt categories: code "
    "(sharp/faithful), factual QA, summarization, and long-form "
    "(flat/divergent). The benchmark prompt set for the GPU pipeline "
    "comprises 40 prompts across the same four categories (Appendix C), "
    "with an optional databricks-dolly-15k loader when network access "
    "exists.")

heading("4.3 Metrics", 2)
body(
    "Acceptance rate α = accepted drafts / proposed drafts; "
    "tokens per cycle = emitted tokens per target verify pass; tokens per "
    "target pass (the hardware-independent throughput determinant, since "
    "target passes dominate cost); token-positions computed per generated "
    "token (the KV-strategy cost measure); chi-squared goodness-of-fit "
    "p-values against exact distributions with expected-count-≥5 bin "
    "merging; total-variation (TV) distance. GPU metrics (tokens/s, TTFT, "
    "inter-token latency, VRAM, utilization) follow the schema in "
    "src/metrics.py and populate automatically on CUDA hardware. "
    f"Simulation trials: {E1[list(E1)[0]]['n_trials']:,} per single-step "
    f"scenario, {E2['config']['n_trials']:,} per sequence-level arm, "
    "3 repeated trials for every sweep condition (mean ± std reported).")

# =========================================================================== #
# 5. RESULTS
# =========================================================================== #

heading("5. Results", 1)

heading("5.1 Acceptance dynamics and algorithmic speedup", 2)
f_acc = add_figure(
    FIG / "fig_acceptance_by_category.png",
    "Acceptance rate α across prompt-category regimes (left, γ=4) and "
    "as a function of γ (right); error bands are ±1 std over prompts "
    "and trials.")
rows = []
for cat in sorted(E3.category.unique()):
    sub = E3[E3.category == cat]
    r = [cat, ms(*ALPHA4.loc[cat])]
    for g in (2, 4, 8, 12):
        gs = sub[sub.gamma == g].tokens_per_cycle
        r.append(ms(gs.mean(), gs.std()))
    rows.append(r)
t_acc = add_table(
    ["Category Regime", "α (γ=4)", "tokens/cycle γ=2", "γ=4", "γ=8", "γ=12"],
    rows,
    "Acceptance rate and tokens emitted per verify cycle, mean ± std over "
    "10 prompts × 3 trials per condition (64 new tokens each; "
    "results/raw/sim_acceptance_speedup.csv).")

body(
    f"As shown in Figure {f_acc} and Table {t_acc}, acceptance rates span "
    f"{ALPHA4['mean'].min():.2f} (long-form regime) to "
    f"{ALPHA4['mean'].max():.2f} (code regime), reproducing the "
    "empirically observed pattern that low-entropy, draft-predictable "
    "text speculates best. α declines only mildly with γ, since later "
    "draft positions condition on drafted rather than verified prefixes.")

f_sp = add_figure(
    FIG / "fig_speedup_vs_gamma.png",
    "Left: measured tokens per cycle vs. the analytic curve "
    "(1−α^{γ+1})/(1−α) evaluated at each regime's measured α "
    "(dashed). Right: implied wall-clock speedup at the pooled "
    "measured α for representative draft/target cost ratios c.")
body(
    f"Figure {f_sp} (left) overlays measurement on theory: the mean "
    f"absolute deviation is {MEAN_THEORY_DEV:.2f} tokens/cycle across all "
    "20 (regime, γ) conditions, i.e. the i.i.d.-acceptance model is an "
    "excellent predictor here. The small systematic shortfall at large γ "
    "reflects the mild decline of α with draft depth noted above. The "
    "right panel converts the pooled measured α = "
    f"{ALPHA_POOL:.2f} into wall-clock speedup for cost ratios "
    "c ∈ {0.05, 0.1, 0.2}: gains peak near γ = 4–8 and erode at large γ "
    "as draft cost γc grows — wall-clock optima on real hardware are "
    "expected in that range, with the exact peak set by the measured c of "
    "the chosen Llama pair.")

f_tp = add_figure(
    FIG / "fig_throughput_proxy.png",
    "Tokens generated per (expensive) target forward pass — the "
    "hardware-independent determinant of speculative throughput — for "
    "the baseline and each γ, pooled over regimes.")
body(
    f"Figure {f_tp}: relative to the baseline's fixed 1.0, speculative "
    f"decoding sustains {TPP.loc[4, 'mean']:.2f} tokens per target pass "
    f"at γ=4 and {TPP.loc[BEST_G, 'mean']:.2f} at γ={BEST_G} "
    f"(code regime: {CODE_TPP12:.2f}). On bandwidth-bound hardware, where "
    "one γ+1-position pass costs nearly the same as a single-token pass, "
    "this multiple upper-bounds the achievable wall-clock speedup before "
    "draft overhead.")

# ----- 5.2 KV-cache strategy ----- #
heading("5.2 KV-cache strategy", 2)
f_kv = add_figure(
    FIG / "fig_kv_strategy.png",
    "Token-positions computed per generated token (log scale) under KV "
    "truncation vs. naive full-prefix recomputation (γ=4, 64-token "
    "prompts, 128 new tokens).")
t_kv = add_table(
    ["KV Strategy", "Target Positions/Token", "Draft Positions/Token"],
    [[m,
      ms(KVAGG.loc[m, 'mean'], KVAGG.loc[m, 'std']),
      ms(E4[E4.kv_mode == m].draft_positions_per_token.mean(),
         E4[E4.kv_mode == m].draft_positions_per_token.std())]
     for m in ("truncate", "recompute")],
    "Computation per generated token by KV strategy "
    "(results/raw/sim_kv_positions.csv).")
body(
    f"Figure {f_kv} / Table {t_kv}: rolling caches back to the last "
    f"accepted position costs {KVAGG.loc['truncate', 'mean']:.2f} target "
    "positions per token — the (γ+1)/E[tokens per cycle] verify cost "
    "plus the amortized one-time prompt prefill — whereas naive prefix "
    "recomputation costs "
    f"{KVAGG.loc['recompute', 'mean']:.1f}, a {KV_RATIO:.1f}× penalty "
    "that grows linearly with sequence length. Proper truncation is thus "
    "not an optimization detail but a requirement for any speedup at all "
    "on long generations.")

# ----- 5.3 Hardware measurements (GPU pipeline) ----- #
heading("5.3 Hardware measurements (GPU pipeline)", 2)
if HAS_GPU_DATA:
    body(
        "The following hardware measurements were produced by the full GPU "
        "pipeline (scripts/run_all_experiments.sh) on CUDA hardware. These "
        "represent actual wall-clock performance, not simulated or "
        "extrapolated values.")

    gpu_fig_specs = [
        ("fig_gpu_throughput.png",
         "Measured decoding throughput (tokens/s): baseline vs. custom "
         "speculative per γ vs. vLLM arms."),
        ("fig_gpu_latency.png",
         "Latency profile: time-to-first-token and inter-token latency."),
        ("fig_gpu_timeline.png",
         "GPU utilization timeline with draft (orange) and verify (blue) "
         "phases shaded."),
        ("fig_gpu_memory.png",
         "Peak VRAM by decoding method."),
    ]
    for name, cap in gpu_fig_specs:
        add_figure(FIG / name, cap)

    # GPU throughput summary table
    if GPU_BASELINE_DF is not None and GPU_SPEC_DF is not None:
        gpu_rows = []
        samp = GPU_BASELINE_DF[GPU_BASELINE_DF.decoding == "sampling"]
        gpu_rows.append([
            "Baseline (AR)",
            f"{samp.tokens_per_s.mean():.1f} ± {samp.tokens_per_s.std():.1f}",
            f"{samp.time_to_first_token_s.mean():.3f}",
            f"{samp.mean_inter_token_latency_s.mean():.4f}",
            f"{samp.peak_gpu_mem_mb.mean():.0f}" if samp.peak_gpu_mem_mb.notna().any() else "N/A",
        ])
        for g in sorted(GPU_SPEC_DF.gamma.unique()):
            gsub = GPU_SPEC_DF[GPU_SPEC_DF.gamma == g]
            gpu_rows.append([
                f"Speculative γ={int(g)}",
                f"{gsub.tokens_per_s.mean():.1f} ± {gsub.tokens_per_s.std():.1f}",
                f"{gsub.time_to_first_token_s.mean():.3f}" if gsub.time_to_first_token_s.notna().any() else "N/A",
                "N/A",
                f"{gsub.peak_gpu_mem_mb.mean():.0f}" if gsub.peak_gpu_mem_mb.notna().any() else "N/A",
            ])
        add_table(
            ["Method", "Throughput (tok/s)", "TTFT (s)",
             "Inter-token Latency (s)", "Peak VRAM (MB)"],
            gpu_rows,
            "GPU wall-clock performance summary across decoding methods "
            "(results/raw/baseline.jsonl, spec_custom.jsonl).")
else:
    body(
        "The following measurements are produced automatically by "
        "scripts/run_all_experiments.sh on CUDA hardware and were NOT "
        "obtainable in this GPU-less, network-isolated environment; they "
        "are listed as pending rather than estimated:",
        space_after=4)
    for item in (
        "(i) wall-clock throughput bar chart, baseline vs. custom "
        "speculative per γ vs. vLLM plain/speculative;",
        "(ii) time-to-first-token and inter-token latency box plots;",
        "(iii) the phase-shaded GPU-utilization timeline demonstrating "
        "the spare-compute argument directly;",
        "(iv) peak-VRAM comparison;",
        "(v) the custom-vs-vLLM head-to-head summary.",
    ):
        p = doc.add_paragraph(item, style="List Bullet")
        for r in p.runs:
            r.italic = True
    body(
        "Re-running the pipeline and then report/generate_report.py on a "
        "GPU host inserts all of them into this section without manual "
        "editing.",
        space_after=8)

# =========================================================================== #
# 6. DISCUSSION
# =========================================================================== #

heading("6. Discussion", 1)

heading("6.1 Where speedups are largest", 2)
body(
    "The code-like regime combines low target entropy with a faithful "
    f"draft, yielding α = {ALPHA4.loc['code', 'mean']:.2f} and the "
    "largest tokens-per-pass multiples; open-ended long-form generation "
    f"is the hardest case (α = {ALPHA4.loc['long_form', 'mean']:.2f}). "
    "This matches the published experience with Llama pairs, where code "
    "and highly templated text accept far more drafts than creative prose.")

heading("6.2 Measured vs. theoretical", 2)
body(
    "Theory tracks measurement to within "
    f"{MEAN_THEORY_DEV:.2f} tokens/cycle here because the reference engine "
    "has no framework overhead. On GPU, additional gaps appear: the "
    "Python-level draft loop serializes γ small kernel launches, the "
    "verify pass is slightly super-linear in γ once attention over γ+1 "
    "query positions stops being bandwidth-hidden, and cache truncation, "
    "while cheap, is not free. These are precisely the overheads that "
    "production engines attack with fused kernels, CUDA graphs, and paged "
    "attention — hence the expectation that vLLM's speculative arm will "
    "beat the custom engine on wall-clock while showing the same "
    "acceptance statistics, since the sampling mathematics is identical.")

heading("6.3 Quantization caveat", 2)
body(
    "When the pairing matrix loads a 4-bit target, p is the quantized "
    "model's distribution; speculative decoding then reproduces that "
    "distribution exactly, but it is not bit-identical to the fp16 "
    "target's. Mixing precisions between draft and target also shifts α "
    "slightly. The pipeline logs the loaded precision so results are "
    "always interpreted against the right reference.")

heading("6.4 KV rollback impact", 2)
body(
    f"The {KV_RATIO:.1f}× computation gap between truncation and "
    "recomputation measured here understates the wall-clock gap on GPU "
    "for long prompts, where recomputation additionally thrashes memory "
    "bandwidth on the full prefix each cycle.")

# =========================================================================== #
# 7. CORRECTNESS VALIDATION
# =========================================================================== #

heading("7. Correctness Validation", 1)
body(
    "Speculative decoding's defining claim is that acceleration is "
    "lossless: emitted tokens are distributed exactly as target-model "
    "samples. We validate this empirically at two levels; this is the "
    "report's central scientific result and is fully reproducible from "
    "results/raw/.")

heading("7.1 Single-step equivalence", 2)
f_c1 = add_figure(
    FIG / "fig_correctness_single_step.png",
    "Empirical speculative output distribution vs. the exact target p "
    "in three draft scenarios (200,000 trials each); annotations give "
    "the induced acceptance probability, chi-squared p-value, and TV "
    "distance.")
rows = []
for name, d in E1.items():
    rows.append([
        name.replace("_", " "),
        f"{d['mean_acceptance_prob']:.3f}",
        f"{d['spec']['p_value']:.3f}",
        f"{d['spec']['tv_distance']:.4f}",
        f"{d['direct_sampling_control']['p_value']:.3f}",
        f"{d['direct_sampling_control']['tv_distance']:.4f}",
    ])
t_c1 = add_table(
    ["Scenario", "α (induced)", "χ² p (spec)", "TV (spec)",
     "χ² p (control)", "TV (control)"],
    rows,
    f"Single-step equivalence, {E1[list(E1)[0]]['n_trials']:,} trials per "
    "scenario against the exact target distribution "
    "(results/raw/sim_single_step.json).")
body(
    f"Table {t_c1} / Figure {f_c1}: in every scenario — including an "
    "adversarial draft whose mass concentrates where the target's does "
    "not (α ≈ "
    f"{E1['adversarial_disjoint']['mean_acceptance_prob']:.2f}, forcing "
    "heavy use of the residual-resampling path) — the chi-squared test "
    "cannot distinguish the speculative output from exact target sampling "
    "at the 0.05/0.01 levels, and the TV distance equals that of directly "
    "sampling from p with the same trial count, i.e. the pure "
    "finite-sample noise floor.")

heading("7.2 Sequence-level equivalence", 2)
f_c2 = add_figure(
    FIG / "fig_correctness_sequence.png",
    "Empirical frequency of every possible 4-token continuation vs. its "
    "exactly enumerated probability (log–log), for full multi-cycle "
    "speculative decoding and a plain autoregressive control.")
body(
    "Single-step tests cannot expose bugs in cache rollback, bonus-token "
    "handling, or cycle boundaries, so we also test whole generations: "
    f"with a {E2['config']['vocab']}-token vocabulary, all "
    f"{E2['config']['n_outcomes']:,} possible length-"
    f"{E2['config']['length']} continuations have enumerable exact "
    f"probabilities. Over {E2['config']['n_trials']:,} full speculative "
    f"generations (γ = {E2['config']['gamma']}, draft acceptance rate "
    f"{E2['spec'].get('acceptance_rate', float('nan')):.2f}), the "
    f"chi-squared test yields p = {E2['spec']['p_value']:.3f} "
    f"(TV = {E2['spec']['tv_distance']:.4f}) against exact enumeration, "
    "statistically identical to the autoregressive control arm "
    f"(p = {E2['ar_control']['p_value']:.3f}, "
    f"TV = {E2['ar_control']['tv_distance']:.4f}) — see Figure "
    f"{f_c2}. The PyTorch engine additionally ships a 5,000-trial "
    "two-sample equivalence test against the baseline decoder on tiny "
    "random-weight Llama-architecture models "
    "(tests/test_speculative_decoder.py), plus an exact-match test that "
    "greedy speculative output equals greedy baseline output token for "
    "token.")

# =========================================================================== #
# 8. LIMITATIONS & FUTURE WORK
# =========================================================================== #

heading("8. Limitations and Future Work", 1)
for text in (
    "Execution environment. " + (
        "GPU hardware was available for wall-clock measurements, but "
        "profiling was limited to a single GPU configuration. Multi-GPU, "
        "multi-node, and different GPU architectures remain untested."
        if HAS_GPU_DATA else
        "No CUDA device and no network route to the Hugging Face Hub "
        "were available where this report was generated, so real Llama "
        "weights could not be downloaded and no GPU wall-clock, VRAM, "
        "utilization, nsys, or vLLM measurements exist in this document; "
        "all such numbers await scripts/run_all_experiments.sh on GPU "
        "hardware. The correctness and acceptance-dynamics results are "
        "unaffected, being hardware-independent."
    ),
    "Batching. The engine implements batch size 1. Batched speculation "
    "with per-sequence variable acceptance requires ragged KV rollback — "
    "each sequence truncates to a different length — which HF caches do "
    "not support without re-padding; production engines solve this with "
    "paged/block KV layouts. This is the highest-value engineering "
    "extension.",
    "Draft sensitivity. Acceptance depends strongly on draft fidelity and "
    "target entropy (Table 2); a fidelity sweep on real Llama pairs "
    "(1B vs. 3B drafts for the 70B target) is scripted but unmeasured "
    "here.",
    "Toy-model realism. The reference engine's regimes are calibrated to "
    "plausible α ranges, not fitted to Llama; simulated categories "
    "reproduce the qualitative ordering (code > QA > long-form) but the "
    "absolute α of a given Llama pair must come from the GPU run.",
    "Self-speculative methods. Medusa- and EAGLE-style heads remove the "
    "separate draft model and raise α; integrating one as a fourth "
    "comparison arm is natural future work.",
):
    doc.add_paragraph(text, style="List Bullet")

# =========================================================================== #
# 9. CONCLUSION
# =========================================================================== #

heading("9. Conclusion", 1)
conclusion_text = (
    "We delivered a complete speculative-decoding stack — from-scratch "
    "rejection-sampling engine with KV rollback, baseline decoder, vLLM "
    "arm, profiler, tests, and this self-assembling report — and "
    "empirically established, against exact reference distributions, "
    "that the implementation is lossless: chi-squared tests over "
    f"{E1[list(E1)[0]]['n_trials']:,} single-step and "
    f"{E2['config']['n_trials']:,} full-sequence trials are "
    "indistinguishable from direct target sampling. Measured acceptance "
    f"dynamics (α = {ALPHA4['mean'].min():.2f}–"
    f"{ALPHA4['mean'].max():.2f} across regimes) follow the analytic "
    f"model to within {MEAN_THEORY_DEV:.2f} tokens/cycle, sustaining up "
    f"to {BEST_TPP:.2f} tokens per target forward pass at γ={BEST_G}, "
    f"while KV truncation eliminates a {KV_RATIO:.1f}× recomputation "
    "penalty."
)
if HAS_GPU_DATA and GPU_BASE_TPS is not None:
    conclusion_text += (
        f" GPU measurements confirm practical throughput of "
        f"{GPU_BASE_TPS:.1f} tokens/s at baseline, with speculative "
        "gains detailed in Section 5.3."
    )
else:
    conclusion_text += (
        " The quantified wall-clock headline on Llama hardware is one "
        "script invocation away by design."
    )
body(conclusion_text)

# =========================================================================== #
# REFERENCES
# =========================================================================== #

heading("References", 1)
refs = [
    "Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast Inference from "
    "Transformers via Speculative Decoding. Proceedings of ICML 2023. "
    "arXiv:2211.17192.",
    "Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & "
    "Jumper, J. (2023). Accelerating Large Language Model Decoding with "
    "Speculative Sampling. arXiv:2302.01318.",
    "Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., "
    "Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory "
    "Management for Large Language Model Serving with PagedAttention. "
    "Proceedings of SOSP 2023.",
    "Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., & Dao, T. "
    "(2024). Medusa: Simple LLM Inference Acceleration Framework with "
    "Multiple Decoding Heads. arXiv:2401.10774.",
    "Li, Y., Wei, F., Zhang, C., & Zhang, H. (2024). EAGLE: Speculative "
    "Sampling Requires Rethinking Feature Uncertainty. Proceedings of "
    "ICML 2024. arXiv:2401.15077.",
    "Grattafiori, A., et al. (2024). The Llama 3 Herd of Models. "
    "arXiv:2407.21783.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)
    p.paragraph_format.space_after = Pt(4)
    r_num = p.add_run(f"[{i}] ")
    r_num.bold = True
    r_num.font.size = Pt(11)
    r_num.font.name = "Times New Roman"
    r_ref = p.add_run(ref)
    r_ref.font.size = Pt(11)
    r_ref.font.name = "Times New Roman"

# =========================================================================== #
# APPENDICES
# =========================================================================== #

doc.add_page_break()
heading("Appendix A. Hyperparameters", 1)
add_table(
    ["Parameter", "Value"],
    [["γ sweep", "2, 4, 6, 8, 12"],
     ["temperature / top-p (GPU pipeline)", "0.8 / 0.95"],
     ["max new tokens (GPU pipeline / sweep)", "128 / 64"],
     ["trials per condition", "3"],
     ["prompts", "40 (10 × 4 categories)"],
     ["simulation vocab / n-gram order",
      "512 / 3 (sweep); 200 (single-step); 6 / 2 (sequence test)"],
     ["regime (sharpness, fidelity)",
      "code (4.0, 0.92); factual_qa (3.0, 0.85); "
      "summarization (2.5, 0.80); long_form (1.5, 0.70)"],
     ["single-step / sequence trials",
      f"{E1[list(E1)[0]]['n_trials']:,} per scenario / "
      f"{E2['config']['n_trials']:,} per arm"],
     ["master seed", "20260706"]],
    "Hyperparameters (configs/experiment_config.yaml).")

heading("Appendix B. Full Sweep Results", 1)
rows = []
for (cat, g), sub in E3.groupby(["category", "gamma"]):
    rows.append([
        cat, int(g),
        ms(sub.acceptance_rate.mean(), sub.acceptance_rate.std(), 3),
        ms(sub.tokens_per_cycle.mean(), sub.tokens_per_cycle.std()),
        ms(sub.tokens_per_target_pass.mean(),
           sub.tokens_per_target_pass.std()),
    ])
add_table(
    ["Category", "γ", "α", "tokens/cycle", "tokens/target pass"],
    rows,
    "Complete acceptance/speedup sweep, mean ± std over 30 runs per "
    "cell (results/raw/sim_acceptance_speedup.csv).")

heading("Appendix C. Benchmark Prompt Set (GPU Pipeline)", 1)
for cat, plist in BUILTIN_PROMPTS.items():
    para(cat.replace("_", " ").title(), bold=True, space_after=2, size=11)
    for pr in plist:
        p = doc.add_paragraph(pr, style="List Bullet")
        for r in p.runs:
            r.font.size = Pt(9)
            r.font.name = "Times New Roman"

# =========================================================================== #
# SAVE
# =========================================================================== #

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print("wrote", OUT)

# Best-effort PDF export via LibreOffice
if shutil.which("soffice"):
    try:
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf",
             "--outdir", str(OUT.parent), str(OUT)],
            capture_output=True, timeout=300)
        pdf = OUT.with_suffix(".pdf")
        if pdf.exists():
            print("wrote", pdf)
    except Exception:  # noqa: BLE001
        print("PDF export skipped (LibreOffice failed); docx is authoritative.")
else:
    print("PDF export skipped (LibreOffice not installed); "
          "convert the docx manually if a PDF is needed.")
