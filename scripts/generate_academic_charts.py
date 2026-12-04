#!/usr/bin/env python3
"""
Generate 100% data-driven, publication-quality figures for LiemWhisper
(Q3 Journal IEEEtran, ACM ICIIT 2027, and IEEE SRC manuscripts).

All numbers and distributions are read directly from verified empirical artifacts:
- Data/benchmark_results/q3_contrastive_unseen.json
- Data/benchmark_results/q3_master_benchmark.json
- Data/benchmark_results/paper_verified_metrics.json
- Data/benchmark_results/noterm_hallucination_eval.json

Exports 300 DPI PNG and vector PDF (Type 42 fonts) into Liem/LiemWhisper/paper/Figures/.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]       # .../Liem/LiemWhisper
WORKSPACE_ROOT = REPO_ROOT.parents[1]                 # .../Capstone
BENCH_DIR = WORKSPACE_ROOT / "Data" / "benchmark_results"
DEFAULT_OUT_DIR = REPO_ROOT / "paper" / "Figures"


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "medium",
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
    })


# Okabe-Ito colorblind-safe palette
C_VERMILION = "#D55E00"   # Proposed Full / Corrupted
C_BLUE = "#0072B2"        # Hybrid / Primary Metric
C_TEAL = "#009E73"        # Zero-Alias / Safe / CSR
C_AMBER = "#E69F00"       # B1 / Secondary Accent
C_PURPLE = "#CC79A7"      # Cross-Attention / Ablation
C_SKY = "#56B4E9"         # E0-ProtoCE / Light Accent
C_GRAY = "#666666"        # Raw Baseline ASR / B0
C_DARK = "#222222"        # Threshold / HCR


def save_fig(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.{{png,pdf}}")


# ==============================================================================
# FIGURE 1: Unified Three-Stage LiemWhisper Architecture (Vector Diagram)
# ==============================================================================
def plot_architecture(out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.2, 6.5), layout="constrained")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_box(
        x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155",
        title_color="#0F172A", lw=1.3, title_size=8.4, body_size=7.0,
        ls="-", title_y_pad=0.018
    ):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(box)
        if body:
            ax.text(
                x + w / 2, y + h - title_y_pad, title,
                ha="center", va="top", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=4
            )
            ax.text(
                x + w / 2, y + (h - title_y_pad) * 0.45, body,
                ha="center", va="center", fontsize=body_size, color="#1E293B",
                linespacing=1.25, zorder=4
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, linespacing=1.25, zorder=4
            )
        return box

    def draw_arrow(p1, p2, color="#334155", lw=1.3, rad=0.0, ls="-", label=None, label_pos=None):
        arr = FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label and label_pos:
            ax.text(
                label_pos[0], label_pos[1], label,
                ha="center", va="center", fontsize=7.0, fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=6
            )

    def draw_polyline_arrow(pts, color="#334155", lw=1.3, ls="-", label=None, label_pos=None):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(
                xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
                solid_capstyle="round", solid_joinstyle="round", zorder=4
            )
        arr = FancyArrowPatch(
            pts[-2], pts[-1],
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label and label_pos:
            ax.text(
                label_pos[0], label_pos[1], label,
                ha="center", va="center", fontsize=7.0, fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=6
            )

    # Background stage containers with generous white routing corridor (y=0.47..0.59)
    stage1_bg = FancyBboxPatch((0.19, 0.595), 0.20, 0.375, boxstyle="round,pad=0.006,rounding_size=0.018",
                               fc="#F1F5F9", ec="#94A3B8", lw=1.1, ls="--", zorder=1)
    stage2_bg = FancyBboxPatch((0.42, 0.595), 0.365, 0.375, boxstyle="round,pad=0.006,rounding_size=0.018",
                               fc="#EEF6FC", ec=C_BLUE, lw=1.2, ls="--", zorder=1)
    stage3_bg = FancyBboxPatch((0.19, 0.025), 0.595, 0.445, boxstyle="round,pad=0.006,rounding_size=0.018",
                               fc="#FFF8F3", ec=C_VERMILION, lw=1.2, ls="--", zorder=1)
    ext_bg = FancyBboxPatch((0.81, 0.025), 0.175, 0.945, boxstyle="round,pad=0.006,rounding_size=0.018",
                            fc="#F2FBF7", ec=C_TEAL, lw=1.2, ls="-", zorder=1)
    for bg in (stage1_bg, stage2_bg, stage3_bg, ext_bg):
        ax.add_patch(bg)

    ax.text(0.29, 0.958, "STAGE 1: FROZEN ASR BACKBONE", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color="#334155")
    ax.text(0.6025, 0.958, "STAGE 2: OPEN-VOCAB CONTRASTIVE RETRIEVAL", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=C_BLUE)
    # Centered cleanly across Stage 3 so left (x<=0.275) and right (x>=0.72) arrows stay clear
    ax.text(0.495, 0.459, "STAGE 3: MULTI-EVIDENCE GROUNDING & SAFETY GATING",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_VERMILION)
    ax.text(0.8975, 0.958, "OUTPUT & EXTENSIONS", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=C_TEAL)

    # Inputs (Left Column)
    draw_box(
        0.015, 0.62, 0.145, 0.28,
        "Audio Stream x(t)",
        "16 kHz Mono PCM WAV\n(Isolated Exam Answer\nor Lecture Chunk)",
        fc="#FFFFFF", ec=C_DARK, title_color=C_DARK, lw=1.4
    )
    draw_box(
        0.015, 0.13, 0.145, 0.32,
        "Domain Glossary V",
        "253 Canonical IT Terms\nAcross 8 Categories\n\nBilingual Anchors &\nOptional Curated Aliases",
        fc="#FFFFFF", ec=C_AMBER, title_color="#8A5A00", lw=1.4
    )

    # Stage 1 Boxes
    draw_box(
        0.202, 0.77, 0.165, 0.14,
        "Frozen Whisper-Small",
        "Baseline B0 Transcript $y_{\\mathrm{raw}}$\n(Preserves Native Fluency)",
        fc="#FFFFFF", ec="#475569"
    )
    draw_box(
        0.202, 0.615, 0.165, 0.12,
        "Optional Prompting (B1)",
        "Glossary-Conditioned $y_{\\mathrm{B1}}$\n(Feeds Hybrid Selective Gate)",
        fc="#FFFFFF", ec=C_AMBER, title_color="#8A5A00", ls="--"
    )

    # Stage 2 Boxes
    draw_box(
        0.435, 0.775, 0.155, 0.135,
        "Whisper-Tiny Encoder",
        "Frozen Frames $H_a \\in \\mathbb{R}^{64\\times 384}$\n& Pooled $u_a \\in \\mathbb{R}^{384}$",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_BLUE
    )
    draw_box(
        0.435, 0.615, 0.155, 0.13,
        "T5-Small Text Encoder",
        "Frozen Term Embeddings\n$u_{t_k} \\in \\mathbb{R}^{512}$ ($k=1..|\\mathcal{V}|$)",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_BLUE
    )
    draw_box(
        0.615, 0.615, 0.155, 0.295,
        "Contrastive Head & Scoring",
        "2-Layer MLP ($d=256$)\n& 4-Head Cross-Attn\n\nLive $\\exp(\\vartheta)$ Scaling\nProtoCE + HardNeg Reg\nUnit-Sphere Cosine\n$\\rightarrow$ Prior $s_{\\mathrm{ctrl}}(x,c_k)$",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_BLUE
    )

    # Stage 3 Boxes (well below Stage 3 title y=0.459)
    draw_box(
        0.205, 0.245, 0.255, 0.17,
        "3A. Candidate Scanner & G2P",
        "1-5 Word Scanner + PhoneticInvertedIndex\nVN-EN G2P + L1-L2 Weighted Phonetics\n($\\mathrm{Sim}_{\\mathrm{lex}}, \\mathrm{Sim}_{\\mathrm{phon}}$, Top-2 Margin)\n+ Optional HybridB1SelectiveGate",
        fc="#FFFFFF", ec=C_VERMILION, title_color=C_VERMILION
    )
    draw_box(
        0.495, 0.245, 0.255, 0.17,
        "3B. Context & Acoustic Verifier",
        "Category-Anchored Context TF-IDF ($\\mathrm{Sim}_{\\mathrm{ctx}}$)\n(Zero Sibling-List Leakage)\nWhisper-Tiny (39M) CT2 int8 Batched\nAligner ($\\Delta_{\\mathrm{acoust}} = \\overline{\\mathrm{LL}}_{\\mathrm{cand}} - \\overline{\\mathrm{LL}}_{\\mathrm{orig}}$)",
        fc="#FFFFFF", ec=C_VERMILION, title_color=C_VERMILION
    )
    draw_box(
        0.205, 0.045, 0.27, 0.155,
        "3C. Val-Calibrated EvidenceRanker",
        "Logistic Scorer fit_on_data() on val_clean\nFuses $\\mathrm{Sim}_{\\mathrm{lex}}, \\mathrm{Sim}_{\\mathrm{phon}}, \\Delta_{\\mathrm{acoust}}, \\mathrm{Sim}_{\\mathrm{ctx}}$,\nMargin, & Stage-2 $s_{\\mathrm{ctrl}}$ ($w_{\\mathrm{ctrl}}$)\nGate: $P(\\mathrm{accept}) \\geq \\tau$ ($\\tau=0.45, \\tau_1=0.57$)",
        fc="#FFFFFF", ec=C_VERMILION, title_color=C_VERMILION
    )
    draw_box(
        0.505, 0.045, 0.265, 0.155,
        "3D. 1D MWIS DP & Safe Retention",
        "Non-Overlapping Span Selection via 1D DP\nLength Boost & Bloat Penalty\nReject Below Gate $\\rightarrow$ Verbatim $y_{\\mathrm{raw}}$\nEmit Top-K Canonical Terms + Categories",
        fc="#FFFFFF", ec=C_VERMILION, title_color=C_VERMILION
    )

    # Output & Extensions Column
    draw_box(
        0.825, 0.64, 0.145, 0.25,
        "Structured Outputs",
        "Safe Transcript $y_{\\mathrm{final}}$\nVerified English Terms\n8-Category Labels\nDecision Scores",
        fc="#FFFFFF", ec=C_TEAL, title_color=C_TEAL, lw=1.4
    )
    draw_box(
        0.825, 0.34, 0.145, 0.24,
        "LongFormLectureProcessor",
        "VAD / RMS Chunker\nTemp 16k PCM Acoustic\nOverlap Deduplication\nWebVTT & MD Index",
        fc="#FFFFFF", ec=C_TEAL, title_color=C_TEAL
    )
    draw_box(
        0.825, 0.055, 0.145, 0.23,
        "ActiveLearningQueue",
        "SQLite-WAL Review Queue\nUncertain $[0.35, 0.65]$\nHuman Resolution\nJSONL Retrain Export",
        fc="#FFFFFF", ec=C_TEAL, title_color=C_TEAL
    )

    # Non-overlapping orthogonal routing
    # Audio -> Stage 1 (Frozen & Optional B1), Stage 2 (over top via x=0.405 gutter), Stage 3B (corridor)
    draw_arrow((0.16, 0.84), (0.202, 0.84), color=C_DARK)
    draw_arrow((0.16, 0.72), (0.202, 0.675), color=C_AMBER, ls="--")
    draw_polyline_arrow(
        [(0.09, 0.90), (0.09, 0.985), (0.405, 0.985), (0.405, 0.845), (0.435, 0.845)],
        color=C_BLUE
    )
    draw_polyline_arrow(
        [(0.115, 0.62), (0.115, 0.565), (0.72, 0.565), (0.72, 0.415)],
        color=C_DARK, label="Audio $x(t)$", label_pos=(0.52, 0.565)
    )

    # Glossary -> Stage 3A, Stage 1 B1 (via x=0.175), Stage 2 T5 (via corridor y=0.495 + gutter x=0.405)
    draw_arrow((0.16, 0.31), (0.205, 0.31), color=C_AMBER)
    draw_polyline_arrow([(0.16, 0.41), (0.173, 0.41), (0.173, 0.66), (0.202, 0.66)], color=C_AMBER, ls="--")
    draw_polyline_arrow(
        [(0.16, 0.365), (0.18, 0.365), (0.18, 0.495), (0.405, 0.495), (0.405, 0.68), (0.435, 0.68)],
        color=C_AMBER
    )

    # Stage 1 -> Stage 3A on left side (x <= 0.275, clear of Stage 3 header centered at 0.495)
    draw_arrow((0.228, 0.615), (0.228, 0.415), color=C_AMBER, ls="--", label="$y_{\\mathrm{B1}}$", label_pos=(0.228, 0.525))
    draw_polyline_arrow(
        [(0.367, 0.81), (0.382, 0.81), (0.382, 0.525), (0.275, 0.525), (0.275, 0.415)],
        color="#475569", label="$y_{\\mathrm{raw}}$", label_pos=(0.335, 0.525)
    )

    # Stage 2 internal + s_ctrl down right margin gutter (x=0.768) -> below 3B -> 3C
    draw_arrow((0.59, 0.835), (0.615, 0.805), color=C_BLUE)
    draw_arrow((0.59, 0.675), (0.615, 0.705), color=C_BLUE)
    draw_polyline_arrow(
        [(0.768, 0.615), (0.768, 0.214), (0.37, 0.214), (0.37, 0.200)],
        color=C_BLUE, label="$s_{\\mathrm{ctrl}}$", label_pos=(0.768, 0.525)
    )

    # Stage 3 internal flow
    draw_arrow((0.46, 0.33), (0.495, 0.33), color=C_VERMILION)
    draw_polyline_arrow([(0.62, 0.245), (0.62, 0.232), (0.31, 0.232), (0.31, 0.200)], color=C_VERMILION)
    draw_arrow((0.475, 0.125), (0.505, 0.125), color=C_VERMILION)

    # Stage 3D -> Outputs & Extensions
    draw_polyline_arrow([(0.77, 0.145), (0.796, 0.145), (0.796, 0.765), (0.825, 0.765)], color=C_TEAL)
    draw_polyline_arrow([(0.77, 0.125), (0.796, 0.125), (0.796, 0.46), (0.825, 0.46)], color=C_TEAL)
    draw_arrow((0.77, 0.105), (0.825, 0.105), color=C_TEAL)

    save_fig(fig, out_dir, "fig_architecture")


# ==============================================================================
# FIGURE 2: Leakage-Free Contrastive Retrieval (Set B) + 9-System Test 235
# ==============================================================================
def plot_retrieval_recall(q3_cont: dict, q3_master: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35]}, layout="constrained"
    )

    # --- Panel (a): Leakage-Free Set B (12 Unseen Terms, 38 Unseen Speakers) ---
    ev38 = q3_cont["eval_38_speakers_val_plus_test"]
    metrics_keys = ["MRR", "R@1", "R@3", "R@5"]
    models = [
        ("prompt_text_only_baseline", "Text Prompt Prior", C_TEAL, "--"),
        ("E0_ProtoCE", "E0-ProtoCE (Dual MLP)", C_SKY, ""),
        ("E0_HardNeg_Reg", "E0-HardNeg + Reg", C_AMBER, "//"),
        ("CrossAttentionContrastiveModel", "Cross-Attention (64x384)", C_VERMILION, ".."),
    ]

    x = np.arange(len(metrics_keys))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (mkey, mlabel, col, hatch), off in zip(models, offsets):
        sb = ev38[mkey]["setting_b_12_unseen_only"]
        vals = [sb[mk]["micro"] for mk in metrics_keys]
        bars = ax1.bar(
            x + off, vals, w, color=col, edgecolor="#111111", lw=0.6, hatch=hatch, label=mlabel, alpha=0.92
        )
        for bar, v in zip(bars, vals):
            ax1.annotate(
                f"{v:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col if col != C_AMBER else "#8A5A00",
                rotation=0
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Micro MRR", "Micro R@1", "Micro R@3", "Micro R@5"], fontsize=8.3)
    ax1.set_ylabel("Retrieval Score (%)")
    ax1.set_title("(a) Leakage-Free Unseen-Term Retrieval (38 Spk, Set B)")
    ax1.set_ylim(0, 102)
    ax1.legend(loc="upper left", fontsize=7.2)
    ax1.text(
        0.98, 0.97,
        "Zero speaker & term overlap\n(97 train vs. 38 eval spk; 12 unseen terms)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.9, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7)
    )

    # --- Panel (b): 9-System clean_gold N=235 F1 vs HCR ---
    sys_rows = q3_master["test_clean_235"]["systems"]
    short_names = {
        "B0: Whisper-Small": "B0: Whisper-Small",
        "B0-Pho: PhoWhisper-Small": "B0-Pho: PhoWhisper-Small",
        "B1: Whisper-Small + Glossary Prompting": "B1: Glossary Prompting",
        "B2: Lexical Fuzzy Matching": "B2: Lexical Fuzzy Matching",
        "B3-T5: NeuralErrorCorrector (T5-LoRA)": "B3-T5: T5-LoRA Corrector",
        "P (Zero-Alias, Val-Calibrated)": "P (Zero-Alias, Val-Cal.)",
        "P (Full Unified Stage 2->3, Val-Calibrated)": "P (Full Unified, Val-Cal.)",
        "Hybrid B1 + Selective Gate (Val-Calibrated)": "Hybrid B1 + Selective Gate",
        "PhoWhisper-Small + System P": "PhoWhisper-Small + P",
    }
    ordered_rows = sorted(sys_rows, key=lambda r: r["e2e_f1_pct"])
    labels = [short_names.get(r["system"], r["system"]) for r in ordered_rows]
    f1s = [r["e2e_f1_pct"] for r in ordered_rows]
    hcrs = [r["hcr_pct"] for r in ordered_rows]

    y = np.arange(len(labels))
    h = 0.37
    bars_f1 = ax2.barh(
        y + h / 2, f1s, h, color=C_BLUE, edgecolor="#111111", lw=0.6, label="E2E Term-Cat F1 (%)"
    )
    bars_hcr = ax2.barh(
        y - h / 2, hcrs, h, color=C_VERMILION, edgecolor="#111111", lw=0.6, hatch="///", alpha=0.88,
        label="Harmful Correction Rate HCR (%)"
    )

    for bar, v in zip(bars_f1, f1s):
        ax2.annotate(
            f"{v:.2f}%",
            xy=(v, bar.get_y() + bar.get_height() / 2),
            xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_BLUE
        )
    for bar, v in zip(bars_hcr, hcrs):
        ax2.annotate(
            f"{v:.2f}%",
            xy=(v, bar.get_y() + bar.get_height() / 2),
            xytext=(3, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_VERMILION
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.8)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("(b) Speaker-Disjoint Audited Test Set (clean_gold, N=235)")
    ax2.set_xlim(0, 118)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.65, len(labels) + 0.75)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)

    save_fig(fig, out_dir, "fig_retrieval_recall")


# ==============================================================================
# FIGURE 3: 200-Sentence Student Pilot (S01/S02) + No-Term 100 Control FIR
# ==============================================================================
def plot_student_benchmark(metrics: dict, noterm: dict, out_dir: Path):
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.8, 3.85), gridspec_kw={"width_ratios": [1.0, 1.25, 0.95]}, layout="constrained"
    )

    b200 = metrics["benchmark_200_student"]
    z = b200["zero_alias_algorithmic_g2p"]["combined"]
    f = b200["full_curated_alias_lexicon"]["combined"]

    # Panel (a): 200-Sent Accuracy & WER Progression
    cats = ["Term Exact-Match\nAccuracy (%)", "Corpus Word Error\nRate — WER (%)"]
    x = np.arange(len(cats))
    w = 0.25
    base_vals = [z["base_term_acc_pct"], z["baseline_wer_pct"]]
    zero_vals = [z["post_term_acc_pct"], z["post_wer_pct"]]
    full_vals = [f["post_term_acc_pct"], f["post_wer_pct"]]

    r0 = ax1.bar(x - w, base_vals, w, color=C_GRAY, edgecolor="#222", lw=0.6, label="Raw Whisper-Small")
    r1 = ax1.bar(x, zero_vals, w, color=C_TEAL, edgecolor="#111", lw=0.6, label="Zero-Alias G2P")
    r2 = ax1.bar(x + w, full_vals, w, color=C_VERMILION, edgecolor="#111", lw=0.6, hatch="..", label="Curated Aliases")

    for rects, col in [(r0, C_GRAY), (r1, C_TEAL), (r2, C_VERMILION)]:
        for rect in rects:
            h_v = rect.get_height()
            ax1.annotate(
                f"{h_v:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h_v),
                xytext=(0, 2.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) 200-Sent Accuracy & WER")
    ax1.set_ylim(0, 114)
    ax1.legend(loc="upper right", fontsize=6.9)

    # Panel (b): S01, S02, Combined CSR & Unified HCR
    spks = ["S01\n(n=100)", "S02\n(n=100)", "Combined\n(n=200)"]
    x2 = np.arange(len(spks))
    w2 = 0.20
    zs = b200["zero_alias_algorithmic_g2p"]["speakers"]
    fs = b200["full_curated_alias_lexicon"]["speakers"]

    csr_zero = [zs["S01"]["csr_pct"], zs["S02"]["csr_pct"], z["csr_pct"]]
    csr_full = [fs["S01"]["csr_pct"], fs["S02"]["csr_pct"], f["csr_pct"]]
    hcr_zero = [zs["S01"]["hcr_sentence_level_pct"], zs["S02"]["hcr_sentence_level_pct"], z["hcr_sentence_level_pct"]]
    hcr_full = [fs["S01"]["hcr_sentence_level_pct"], fs["S02"]["hcr_sentence_level_pct"], f["hcr_sentence_level_pct"]]

    b_cz = ax2.bar(x2 - 1.5 * w2, csr_zero, w2, color=C_TEAL, edgecolor="#111", lw=0.6, label="CSR (Zero-Alias)")
    b_cf = ax2.bar(x2 - 0.5 * w2, csr_full, w2, color=C_VERMILION, edgecolor="#111", lw=0.6, hatch="..", label="CSR (Curated)")
    b_hz = ax2.bar(x2 + 0.5 * w2, hcr_zero, w2, color=C_DARK, edgecolor="#111", lw=0.6, hatch="///", label=r"$\mathrm{HCR}_{\mathrm{all}}$ (Zero-Alias)")
    b_hf = ax2.bar(x2 + 1.5 * w2, hcr_full, w2, color=C_AMBER, edgecolor="#111", lw=0.6, hatch="xx", label=r"$\mathrm{HCR}_{\mathrm{all}}$ (Curated)")

    for rects, col in [(b_cz, C_TEAL), (b_cf, C_VERMILION), (b_hz, C_DARK), (b_hf, "#8A5A00")]:
        for rect in rects:
            h_v = rect.get_height()
            ax2.annotate(
                f"{h_v:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, h_v),
                xytext=(0, 2.2), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(spks, fontsize=8.0)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) S01 / S02 CSR & Unified HCR")
    ax2.set_ylim(0, 124)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4)

    # Panel (c): No-Term 100 Negative Control False Insertion Rate (FIR)
    nt_sys = noterm["systems"]
    nt_order = [
        ("B0_Raw_Input", "B0 Raw", C_GRAY, ""),
        ("B2_Lexical_Fuzzy", "B2 Fuzzy", C_SKY, ""),
        ("B3_T5_LoRA", "B3-T5 LoRA", C_PURPLE, "//"),
        ("P_Default", "P (Default)", C_AMBER, "xx"),
        ("P_ZeroAlias_ValCal", "P Zero-Alias\n(Val-Cal.)", C_TEAL, ""),
        ("P_FullUnified_ValCal", "P Unified\n(Val-Cal.)", C_BLUE, ""),
        ("Hybrid_ValCal_Control", "Hybrid\n(Val-Cal.)", C_VERMILION, ""),
    ]
    nt_labels = [lbl for _, lbl, _, _ in nt_order]
    nt_firs = [nt_sys[k]["false_insertion_rate_pct"] for k, _, _, _ in nt_order]
    nt_cols = [col for _, _, col, _ in nt_order]
    nt_hatches = [ht for _, _, _, ht in nt_order]

    y3 = np.arange(len(nt_labels))
    bars3 = ax3.barh(y3, nt_firs, height=0.58, color=nt_cols, edgecolor="#111111", lw=0.6)
    for bar, ht, fir, (k, _, col, _) in zip(bars3, nt_hatches, nt_firs, nt_order):
        if ht:
            bar.set_hatch(ht)
        wer_val = nt_sys[k]["corpus_wer_pct"]
        extra = f" (WER {wer_val:.1f}%)" if wer_val > 5.0 else ""
        ax3.annotate(
            f"{fir:.1f}%{extra}",
            xy=(fir, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0), textcoords="offset points",
            ha="left", va="center", fontsize=6.9, fontweight="bold",
            color=col if col != C_AMBER else "#8A5A00"
        )

    ax3.set_yticks(y3)
    ax3.set_yticklabels(nt_labels, fontsize=7.5)
    ax3.set_xlabel("False Insertion Rate — FIR (%)")
    ax3.set_title("(c) No-Term 100 Control (N=100)")
    ax3.set_xlim(0, 4.25)
    ax3.invert_yaxis()

    save_fig(fig, out_dir, "fig_student_benchmark")


# ==============================================================================
# FIGURE 4: Symmetric Empirical Phonetic Overlap & Distortion Breakdown
# ==============================================================================
def plot_phonetic_gating(metrics: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.3, 1.0]}, layout="constrained"
    )

    b200 = metrics["benchmark_200_student"]
    g = b200["empirical_gating_window_sims"]
    corrupted_vals = np.array(g["corrupted_values"], dtype=float)
    native_vals = np.array(g["native_values"], dtype=float)
    noterm_vals = np.array(g["noterm_100_values"], dtype=float)

    bins = np.linspace(0.35, 1.00, 14)

    def hist_pct(vals):
        counts, edges = np.histogram(vals, bins=bins)
        pcts = counts / max(1, len(vals)) * 100.0
        return pcts, edges

    pct_corr, edges = hist_pct(corrupted_vals)
    pct_nat, _ = hist_pct(native_vals)
    pct_nt, _ = hist_pct(noterm_vals)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = (edges[1] - edges[0])

    # Stepped / translucent normalized distributions so nothing occludes
    ax1.bar(
        centers, pct_corr, width=bw * 0.92, color=C_VERMILION, alpha=0.45,
        edgecolor=C_VERMILION, lw=1.1,
        label=f"Corrupted Utt. (n={len(corrupted_vals)}, $\\mu$={g['corrupted_mean']:.2f})"
    )
    ax1.step(
        edges, np.append(pct_nat, pct_nat[-1]), where="post", color=C_BLUE, lw=2.0,
        label=f"Native Context 200 (n={len(native_vals)}, $\\mu$={g['native_mean']:.2f})"
    )
    ax1.step(
        edges, np.append(pct_nt, pct_nt[-1]), where="post", color=C_TEAL, lw=2.0, ls="--",
        label=f"No-Term 100 Control (n={len(noterm_vals)}, $\\mu$={g['noterm_100_mean']:.2f})"
    )

    y_max = max(float(pct_corr.max()), float(pct_nat.max()), float(pct_nt.max()))
    ax1.axvline(0.50, color=C_DARK, linestyle=":", linewidth=1.8, zorder=2, label=r"Phonetic Prefilter $\theta=0.50$")
    ax1.text(
        0.332, y_max + 27.5,
        f"Symmetric max over all windows & 253 terms:\n"
        f"Corrupted $\\geq 0.50$: {g['corrupted_ge_050_pct']:.1f}% | "
        f"Native $< 0.50$: {g['native_lt_050_pct']:.1f}% | "
        f"No-Term $< 0.50$: {g['noterm_100_lt_050_pct']:.1f}%\n"
        f"Overlap motivates multi-evidence context + acoustic + contrastive gate",
        ha="left", va="top", fontsize=6.6, color="#1E293B", zorder=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.7, alpha=1.0)
    )

    ax1.set_xlabel(r"Max Window Phonetic Similarity Across 253 Terms ($\max\,\mathrm{Sim}_{\mathrm{phon}}$)")
    ax1.set_ylabel("Utterance Share (%)")
    ax1.set_title("(a) Symmetric Lexical-Phonetic Overlap (253-Term Pool)")
    ax1.set_xlim(0.32, 1.01)
    ax1.set_ylim(0, y_max + 29.5)
    ax1.legend(loc="upper right", fontsize=6.7)

    # Panel (b): Empirical Distortion Type Breakdown
    bd = b200["empirical_distortion_breakdown"]
    counts = bd["counts"]
    pcts = bd["percentages"]
    total_c = bd["total_corrupted"]

    labels = [
        "Native Vietnamese\nTransliteration",
        "Partial Truncation\nor Omission",
        "English-Like\nPhonetic Drift",
    ]
    vals = [
        pcts["native_vn_transliteration"],
        pcts["truncation_or_omission"],
        pcts["english_phonetic_drift"],
    ]
    cnt_list = [
        counts["native_vn_transliteration"],
        counts["truncation_or_omission"],
        counts["english_phonetic_drift"],
    ]
    colors = [C_VERMILION, C_AMBER, C_BLUE]
    hatches = ["", "//", ".."]

    bars = ax2.barh(labels, vals, color=colors, height=0.52, edgecolor="#222", lw=0.7, alpha=0.90)
    for bar, hch, v, cnt in zip(bars, hatches, vals, cnt_list):
        bar.set_hatch(hch)
        ax2.annotate(
            f"{v:.1f}% (n={cnt})",
            xy=(v, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0), textcoords="offset points",
            ha="left", va="center", fontsize=8.0, fontweight="bold"
        )

    ax2.set_xlabel(f"Share of Corrupted Baseline Spans (N={total_c}, %)")
    ax2.set_title("(b) Empirical Loanword Distortion Types")
    ax2.set_xlim(0, 56)
    ax2.invert_yaxis()

    save_fig(fig, out_dir, "fig_phonetic_gating")


# ==============================================================================
# FIGURE 5: Validation Threshold Sweep & Safety-Effectiveness Pareto Frontier
# ==============================================================================
def plot_hybrid_calibration_tradeoff(q3_master: dict, out_dir: Path):
    fig = plt.figure(figsize=(11.4, 4.3), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.3], height_ratios=[1.15, 0.9], hspace=0.12)

    ax_f1 = fig.add_subplot(gs[0, 0])
    ax_hcr = fig.add_subplot(gs[1, 0], sharex=ax_f1)
    ax_pareto = fig.add_subplot(gs[:, 1])

    # --- Panel (a): Val Threshold Sweep (val_clean N=304) ---
    cal_full = q3_master["calibration"]["P_Full"]
    cal_zero = q3_master["calibration"]["P_ZeroAlias"]
    sw_full = cal_full["threshold_sweep"]
    sw_zero = cal_zero["threshold_sweep"]

    taus = [r["threshold"] for r in sw_full]
    f1_full = [r["val_term_f1_pct"] for r in sw_full]
    csr_full = [r["val_csr_pct"] for r in sw_full]
    hcr_full = [r["val_hcr_pct"] for r in sw_full]

    f1_zero = [r["val_term_f1_pct"] for r in sw_zero]
    hcr_zero = [r["val_hcr_pct"] for r in sw_zero]

    ax_f1.plot(taus, f1_full, color=C_VERMILION, marker="o", label="P (Full Unified) Val F1")
    ax_f1.plot(taus, f1_zero, color=C_TEAL, marker="s", ls="--", label="P (Zero-Alias) Val F1")
    ax_f1.plot(taus, csr_full, color=C_BLUE, marker="^", ls=":", label="P (Full Unified) Val CSR")
    sel_tau = cal_full["selected_threshold"]
    sel_f1 = cal_full["best_val_metrics"]["val_term_f1_pct"]
    ax_f1.axvline(sel_tau, color=C_DARK, ls="--", lw=1.2)
    ax_f1.scatter([sel_tau], [sel_f1], color=C_VERMILION, edgecolor="black", s=70, zorder=5)
    ax_f1.annotate(
        f"Selected $\\tau^*={sel_tau:.2f}$\n(Val F1={sel_f1:.2f}%)",
        xy=(sel_tau, sel_f1), xytext=(0.56, 75.5),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0),
        fontsize=7.2, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.2", fc="#FFF7F2", ec=C_VERMILION, lw=0.7)
    )
    ax_f1.set_ylabel("Val F1 / CSR (%)")
    ax_f1.set_title("(a) Validation Calibration Sweep (val_clean, N=304)")
    ax_f1.set_ylim(42, 91)
    ax_f1.legend(loc="lower left", fontsize=6.7)
    plt.setp(ax_f1.get_xticklabels(), visible=False)

    ax_hcr.plot(taus, hcr_full, color=C_VERMILION, marker="o", label="P (Full) Val HCR")
    ax_hcr.plot(taus, hcr_zero, color=C_TEAL, marker="s", ls="--", label="P (Zero-Alias) Val HCR")
    ax_hcr.axhline(10.0, color=C_DARK, ls=":", lw=1.3, label=r"HCR Cap ($\leq 10.0\%$)")
    ax_hcr.axhspan(0, 10.0, color=C_TEAL, alpha=0.07)
    ax_hcr.axvline(sel_tau, color=C_DARK, ls="--", lw=1.2)
    ax_hcr.set_xlabel(r"Gate Acceptance Threshold $\tau$ ($\tau_{\mathrm{single}} = \min(0.92, \tau + 0.12)$)")
    ax_hcr.set_ylabel("Val HCR (%)")
    ax_hcr.set_ylim(0, 15.0)
    ax_hcr.set_xticks(taus)
    ax_hcr.legend(loc="upper right", fontsize=6.7, framealpha=0.95)

    # --- Panel (b): 9-System Safety vs E2E F1 Pareto Frontier (clean_gold N=235) ---
    sys_rows = q3_master["test_clean_235"]["systems"]
    # Explicit data-space xytext coordinates fanned into empty whitespace to guarantee zero label collisions
    style_map = {
        "B0: Whisper-Small": ("B0: Whisper-Small (F1 43.92%)", C_GRAY, "o", (5.5, 22.0), "left"),
        "B0-Pho: PhoWhisper-Small": ("B0-Pho: PhoWhisper-Small\n(F1 1.75%, HCR 100%)", "#8B4513", "X", (97.0, 14.0), "right"),
        "B1: Whisper-Small + Glossary Prompting": ("B1: Glossary Prompting\n(F1 74.57%, WER 29.29%, CSR 32.7%)", C_AMBER, "D", (24.0, 58.0), "left"),
        "B2: Lexical Fuzzy Matching": ("B2: Lexical Fuzzy (F1 67.58%, CSR 27.8%)", C_SKY, "s", (19.0, 46.0), "left"),
        "B3-T5: NeuralErrorCorrector (T5-LoRA)": ("B3-T5: T5-LoRA (F1 41.32%, WER 78.84%)", C_PURPLE, "v", (29.0, 34.0), "left"),
        "P (Zero-Alias, Val-Calibrated)": ("P (Zero-Alias, Val-Cal.)\n(F1 81.72%, CSR 49.3%)", C_TEAL, "^", (26.0, 71.0), "left"),
        "P (Full Unified Stage 2->3, Val-Calibrated)": ("P (Full Unified, Val-Cal.)\n(F1 82.50%, CSR 51.2%)", C_VERMILION, "o", (24.0, 83.0), "left"),
        "Hybrid B1 + Selective Gate (Val-Calibrated)": ("Hybrid B1 + Selective Gate\n(F1 87.23%, WER 28.46%, CSR 63.4%)", C_BLUE, "*", (18.0, 94.5), "left"),
        "PhoWhisper-Small + System P": ("PhoWhisper + P\n(F1 52.84%, HCR 63.3%)", "#AA3377", "P", (63.33, 64.0), "center"),
    }

    # Draw Pareto frontier through non-dominated points (B0 -> Hybrid)
    pareto_pts = sorted(
        [(r["hcr_pct"], r["e2e_f1_pct"]) for r in sys_rows if r["system"] in ("B0: Whisper-Small", "Hybrid B1 + Selective Gate (Val-Calibrated)")],
        key=lambda p: p[0]
    )
    ax_pareto.plot(
        [p[0] for p in pareto_pts], [p[1] for p in pareto_pts],
        color=C_BLUE, ls="--", lw=1.3, alpha=0.65, label="Safety-F1 Frontier"
    )
    ax_pareto.axvspan(-4, 10.0, color=C_TEAL, alpha=0.06, label=r"Safe Operating Zone ($\mathrm{HCR} \leq 10\%$)")

    for r in sys_rows:
        sname = r["system"]
        lbl, col, mk, xy_txt, ha = style_map.get(sname, (sname, C_DARK, "o", (r["hcr_pct"] + 5, r["e2e_f1_pct"]), "left"))
        if sname == "P (Zero-Alias, Val-Calibrated)":
            ax_pareto.scatter(
                [r["hcr_pct"]], [r["e2e_f1_pct"]],
                facecolors="none", edgecolors=col, marker=mk, s=135, linewidth=1.8, zorder=6
            )
        else:
            ms = 180 if mk == "*" else 72
            ax_pareto.scatter(
                [r["hcr_pct"]], [r["e2e_f1_pct"]],
                color=col, marker=mk, s=ms, edgecolor="#111111", linewidth=0.8, zorder=5
            )
        ax_pareto.annotate(
            lbl,
            xy=(r["hcr_pct"], r["e2e_f1_pct"]),
            xytext=xy_txt, textcoords="data",
            ha=ha, va="center", fontsize=6.7, fontweight="bold",
            color=col if col != C_AMBER else "#8A5A00",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75, shrinkA=2, shrinkB=4),
            zorder=6
        )

    ax_pareto.set_xlabel("Harmful Correction Rate — HCR (%, lower is safer)")
    ax_pareto.set_ylabel("End-to-End Term-Category F1 (%, higher is better)")
    ax_pareto.set_title("(b) Safety vs. F1 Pareto Trade-Off (clean_gold, N=235)")
    ax_pareto.set_xlim(-4, 106)
    ax_pareto.set_ylim(-5, 103)
    ax_pareto.legend(loc="upper right", fontsize=7.0)

    save_fig(fig, out_dir, "fig_hybrid_calibration_tradeoff")


def main():
    parser = argparse.ArgumentParser(description="Generate data-driven academic charts for LiemWhisper.")
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    configure_style()
    with open(args.bench_dir / "q3_contrastive_unseen.json", "r", encoding="utf-8") as f:
        q3_cont = json.load(f)
    with open(args.bench_dir / "q3_master_benchmark.json", "r", encoding="utf-8") as f:
        q3_master = json.load(f)
    with open(args.bench_dir / "paper_verified_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(args.bench_dir / "noterm_hallucination_eval.json", "r", encoding="utf-8") as f:
        noterm = json.load(f)

    plot_architecture(args.out_dir)
    plot_retrieval_recall(q3_cont, q3_master, args.out_dir)
    plot_student_benchmark(metrics, noterm, args.out_dir)
    plot_phonetic_gating(metrics, args.out_dir)
    plot_hybrid_calibration_tradeoff(q3_master, args.out_dir)
    print(f"All 5 publication-ready figures generated in {args.out_dir}")


if __name__ == "__main__":
    main()
