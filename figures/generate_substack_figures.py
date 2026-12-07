#!/usr/bin/env python3
"""Generate publication/Substack-ready summary figures for cellGemmaEval.

Outputs (saved in figures/):
  - fig1_zub2015_melphalan_evaluation.{png,svg}
  - fig2_cross_paper_correspondence.{png,svg}

Usage on Saga:
  module load matplotlib/3.9.2-gfbf-2024a
  python3 figures/generate_substack_figures.py
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#1A1A1A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

C_SLATE = "#64748B"
C_LIGHT = "#CBD5E1"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_TEAL = "#0D9488"
C_BLUE = "#2563EB"
C_INDIGO = "#4F46E5"


def load_tsv(path: Path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["gene"].upper()] = {
                k: (float(v) if v not in ("", None) else None)
                for k, v in r.items()
                if k != "gene"
            }
    return out


def make_fig1_zub2015():
    p1 = ROOT / "01_zub2015_rpmi8226_melphalan"
    gt = load_tsv(p1 / "data/prepared/zub2015_ground_truth.tsv")
    pred = load_tsv(p1 / "results/predictions/sens_melphalan_5uM_tahoe_ensemble.tsv")
    metrics = json.load(open(p1 / "results/analysis/metrics_summary.json", encoding="utf-8"))

    fig = plt.figure(figsize=(16.2, 5.7), dpi=300)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.02, 1.02, 1.24],
        wspace=0.40, top=0.79, bottom=0.14, left=0.055, right=0.985,
    )

    fig.suptitle(
        "Study 1: CellGemma vs. Zub et al. (2015) — Melphalan Resistance in RPMI8226 Multiple Myeloma",
        fontsize=13.5, fontweight="bold", y=0.955, color="#0F172A",
    )
    fig.text(
        0.52, 0.89,
        "Out-of-distribution test (neither RPMI8226 nor Melphalan in CellGemma training data): acute mRNA shows no positive correlation, and chronic resistance drivers are missed.",
        ha="center", fontsize=10, color="#475569",
    )

    # ---- Panel A: Acute 6h mRNA (GSE60970) vs CellGemma 5 uM pred_lfc ----
    ax1 = fig.add_subplot(gs[0, 0])
    common_ac = [g for g in pred if g in gt and gt[g]["gse_acute_sens_log2fc"] is not None]
    x_ac = np.array([gt[g]["gse_acute_sens_log2fc"] for g in common_ac])
    y_ac = np.array([pred[g]["pred_lfc_mean"] for g in common_ac])

    ax1.axhline(0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    ax1.axvline(0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    ax1.scatter(x_ac, y_ac, s=6, alpha=0.22, color=C_SLATE, edgecolors="none", rasterized=True, zorder=2)

    m_ac, b_ac = np.polyfit(x_ac, y_ac, 1)
    xs = np.linspace(np.percentile(x_ac, 0.2), np.percentile(x_ac, 99.8), 100)
    ax1.plot(xs, m_ac * xs + b_ac, color=C_RED, lw=1.6, zorder=4)

    hl_a = [
        ("MYC", (-24, -18)),
        ("CXCL8", (-56, -4)),
        ("SOD2", (14, 34)),
        ("AKR1C3", (38, 12)),
        ("G6PD", (38, -8)),
        ("CDKN1A", (20, -28)),
    ]
    for g, (dx, dy) in hl_a:
        if g in pred and g in gt and gt[g]["gse_acute_sens_log2fc"] is not None:
            gx, gy = gt[g]["gse_acute_sens_log2fc"], pred[g]["pred_lfc_mean"]
            ax1.scatter([gx], [gy], s=34, color=C_RED, edgecolors="white", lw=0.6, zorder=5)
            ax1.annotate(
                g, (gx, gy), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="-", color="#991B1B", lw=0.65), zorder=6,
            )

    m_ac_s2 = metrics["sens_melphalan_5uM_tahoe"]["gse_acute_sens_log2fc"]["pred_lfc"]
    m_ac_s1 = metrics["sens_melphalan_5uM_tahoe"]["gse_acute_sens_log2fc"]["stage1_vote"]
    ax1.text(
        0.04, 0.965,
        f"n = {m_ac_s2['n_all']:,} genes\n"
        f"Stage-2 r = {m_ac_s2['all_pearson']:+.3f} (ρ = {m_ac_s2['all_spearman']:+.3f})\n"
        f"Stage-1 sign match = {m_ac_s1['both_sign_acc']*100:.1f}% (anti-corr.)",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.9),
    )
    ax1.set_title("A. Acute 6 h mRNA (GSE60970) vs. CellGemma")
    ax1.set_xlabel("Published Acute Melphalan log2FC (8226_T vs. C)")
    ax1.set_ylabel("CellGemma Predicted logFC (5 µM, tahoe)")
    ax1.set_xlim(-3.2, 3.2)
    ax1.set_ylim(-0.36, 0.28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel B: Chronic SILAC Proteome (S1 Table) vs CellGemma 5 uM ----
    ax2 = fig.add_subplot(gs[0, 1])
    common_pr = [g for g in pred if g in gt and gt[g]["s1_silac_log2fc"] is not None]
    x_pr = np.array([gt[g]["s1_silac_log2fc"] for g in common_pr])
    y_pr = np.array([pred[g]["pred_lfc_mean"] for g in common_pr])

    ax2.axhline(0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    ax2.axvline(0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    ax2.scatter(x_pr, y_pr, s=16, alpha=0.45, color=C_BLUE, edgecolors="none", zorder=2)

    m_pr, b_pr = np.polyfit(x_pr, y_pr, 1)
    xs2 = np.linspace(x_pr.min(), x_pr.max(), 100)
    ax2.plot(xs2, m_pr * xs2 + b_pr, color=C_AMBER, lw=1.6, zorder=4)

    hl_b = [
        ("AKR1C3", (-46, 16)),
        ("AKR1C1", (-46, -18)),
        ("G6PD", (14, 14)),
        ("LDHA", (14, -14)),
        ("CS", (-26, -18)),
    ]
    for g, (dx, dy) in hl_b:
        if g in pred and g in gt and gt[g]["s1_silac_log2fc"] is not None:
            gx, gy = gt[g]["s1_silac_log2fc"], pred[g]["pred_lfc_mean"]
            ax2.scatter([gx], [gy], s=38, color=C_AMBER, edgecolors="#1E293B", lw=0.6, zorder=5)
            ax2.annotate(
                g, (gx, gy), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, fontweight="bold", color="#92400E",
                arrowprops=dict(arrowstyle="-", color="#92400E", lw=0.65), zorder=6,
            )

    m_pr_s2 = metrics["sens_melphalan_5uM_tahoe"]["s1_silac_log2fc"]["pred_lfc"]
    m_pr_s1 = metrics["sens_melphalan_5uM_tahoe"]["s1_silac_log2fc"]["stage1_vote"]
    ax2.text(
        0.04, 0.965,
        f"n = {m_pr_s2['n_all']} SILAC proteins\n"
        f"Stage-2 r = {m_pr_s2['all_pearson']:+.3f} (ρ = {m_pr_s2['all_spearman']:+.3f})\n"
        f"Stage-1 BalAcc = {m_pr_s1['both_bal_acc']*100:.1f}% (p = {m_pr_s1['both_fisher_p']:.1e})",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor="#FDE68A", lw=0.9),
    )
    ax2.set_title("B. Chronic SILAC Proteome (LR5/8226) vs. CellGemma")
    ax2.set_xlabel("Published SILAC Proteome log2(LR5 / 8226)")
    ax2.set_ylabel("CellGemma Predicted logFC (5 µM, tahoe)")
    ax2.set_ylim(-0.34, 0.20)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---- Panel C: Signature Zub et al. (2015) Resistance Markers ----
    ax3 = fig.add_subplot(gs[0, 2])
    markers = [
        ("AKR1C2", "AKR1C"),
        ("AKR1C3", "AKR1C"),
        ("GADD45A", "DNA dmg"),
        ("CXCL8", "IL8/VEGF"),
        ("G6PD", "Warburg"),
        ("MYC", "IL8/VEGF"),
        ("PKM", "Warburg"),
        ("LDHA", "Warburg"),
        ("CS", "TCA"),
        ("CDKN1A", "DNA dmg"),
    ]
    y_pos = np.arange(len(markers))
    lr5_vals = [gt[g]["gse_chronic_lr5_vs_sens_log2fc"] or 0.0 for g, _ in markers]
    silac_vals = [gt[g]["s1_silac_log2fc"] for g, _ in markers]
    cg_raw = [pred[g]["residual_delta_mean"] if g in pred else 0.0 for g, _ in markers]
    cg_uncalled = [
        (pred[g]["up_votes"] == 0 and pred[g]["down_votes"] == 0) if g in pred else True
        for g, _ in markers
    ]

    h = 0.27
    ax3.axvline(0, color="#64748B", lw=0.9)
    ax3.barh(y_pos - h, lr5_vals, height=h, color=C_BLUE, alpha=0.88, label="Published LR5 mRNA (log2FC)")
    s_y = [i for i, v in enumerate(silac_vals) if v is not None]
    s_v = [v for v in silac_vals if v is not None]
    ax3.barh(np.array(s_y), s_v, height=h, color=C_TEAL, alpha=0.90, label="Published SILAC Prot (log2FC)")
    ax3.barh(y_pos + h, cg_raw, height=h, color=C_RED, alpha=0.90, label="CellGemma 5 µM residual Δ")

    for i, (v, uncalled) in enumerate(zip(cg_raw, cg_uncalled)):
        if uncalled:
            ax3.text(0.12, i + h, "not called", va="center", ha="left", fontsize=7.5, color="#991B1B", style="italic")
        elif abs(v) < 0.05:
            lbl = "≈0" if abs(v) < 0.005 else f"{v:+.2f}"
            ax3.text(max(0.12, v + 0.12), i + h, lbl, va="center", ha="left", fontsize=7.3, color="#991B1B")

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f"{g}  ({pw})" for g, pw in markers], fontsize=8.4)
    ax3.invert_yaxis()
    ax3.set_xlabel("Log2 Fold-Change / Predicted Residual Δ")
    ax3.set_title("C. Flagship Melphalan-Resistance Markers")
    ax3.set_xlim(-2.0, 5.4)
    ax3.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    for ext in ("png", "svg"):
        out = FIGDIR / f"fig1_zub2015_melphalan_evaluation.{ext}"
        fig.savefig(out, dpi=300)
        print(f"Saved {out}")
    plt.close(fig)


def make_fig2_cross_paper():
    m1 = json.load(open(ROOT / "01_zub2015_rpmi8226_melphalan/results/analysis/metrics_summary.json", encoding="utf-8"))
    m2 = json.load(open(ROOT / "02_iveland2025_a549_pemetrexed_entinostat/results/analysis/tuned_eval_p1.json", encoding="utf-8"))
    m3 = json.load(open(ROOT / "03_yang2026_cvid_monocytes_tcells/results/analysis/tuned_eval_p4.json", encoding="utf-8"))
    gt3 = load_tsv(ROOT / "03_yang2026_cvid_monocytes_tcells/data/prepared/paper4_cd14_gt.tsv")
    ifng3 = load_tsv(ROOT / "03_yang2026_cvid_monocytes_tcells/results/predictions_tuned/p4_cd14_IFNG_T07_M10.tsv")

    fig = plt.figure(figsize=(16.8, 6.4), dpi=300)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.30, 1.08, 1.16],
        wspace=0.40, top=0.73, bottom=0.14, left=0.165, right=0.98,
    )

    fig.suptitle(
        "From Out-of-Distribution Failure to In-Distribution Signal Across Three Published Studies",
        fontsize=14.0, fontweight="bold", y=0.955, color="#0F172A",
    )
    fig.text(
        0.52, 0.895,
        "CellGemma Stage-1 [S1] predictions align closely with published RNA-seq and proteomics once the cell type and perturbation fall inside its training distribution.",
        ha="center", fontsize=10.2, color="#475569",
    )

    # ---- Panel A: Bidirectional Balanced Accuracy & Fisher p across all 3 papers ----
    ax1 = fig.add_subplot(gs[0, 0])
    rows = [
        ("Study 1: Zub (2015)\nRPMI8226 Acute mRNA",
         m1["sens_melphalan_5uM_tahoe"]["gse_acute_sens_log2fc"]["stage1_vote"]["both_bal_acc"] * 100,
         m1["sens_melphalan_5uM_tahoe"]["gse_acute_sens_log2fc"]["stage1_vote"]["both_mcc"],
         m1["sens_melphalan_5uM_tahoe"]["gse_acute_sens_log2fc"]["stage1_vote"]["both_fisher_p"],
         C_RED, "anti-corr."),
        ("Study 1: Zub (2015)\nRPMI8226 Chronic SILAC",
         m1["sens_melphalan_5uM_tahoe"]["s1_silac_log2fc"]["stage1_vote"]["both_bal_acc"] * 100,
         m1["sens_melphalan_5uM_tahoe"]["s1_silac_log2fc"]["stage1_vote"]["both_mcc"],
         m1["sens_melphalan_5uM_tahoe"]["s1_silac_log2fc"]["stage1_vote"]["both_fisher_p"],
         C_AMBER, "p=2.4e-3"),
        ("Study 2: Iveland (2025)\nA549 PMX+MS-275 Combo",
         m2["PMX + MS-275 Combo"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_bal_acc"] * 100,
         m2["PMX + MS-275 Combo"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_mcc"],
         m2["PMX + MS-275 Combo"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_fisher_p"],
         C_SLATE, "n.s."),
        ("Study 2: Iveland (2025)\nA549 MS-275 (Entinostat)",
         m2["MS-275 (Entinostat) 5 uM"]["TUNED rich T0.3 M5"]["stage1"]["sig_called_bal_acc"] * 100,
         m2["MS-275 (Entinostat) 5 uM"]["TUNED rich T0.3 M5"]["stage1"]["sig_called_mcc"],
         m2["MS-275 (Entinostat) 5 uM"]["TUNED rich T0.3 M5"]["stage1"]["sig_called_fisher_p"],
         C_SLATE, "n.s."),
        ("Study 2: Iveland (2025)\nA549 PMX 0.5 µM (Tuned)",
         m2["PMX 0.5 uM"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_bal_acc"] * 100,
         m2["PMX 0.5 uM"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_mcc"],
         m2["PMX 0.5 uM"]["TUNED rich T0.7 M10"]["stage1"]["sig_called_fisher_p"],
         C_BLUE, "p=5.0e-3"),
        ("Study 3: Yang (2026)\nCD3+ T-cell IFNG (ctrl)",
         m3["BASE CD3+ IFNG T0.7 M2"]["rna_s1"]["sig_called_bal_acc"] * 100,
         m3["BASE CD3+ IFNG T0.7 M2"]["rna_s1"]["sig_called_mcc"],
         m3["BASE CD3+ IFNG T0.7 M2"]["rna_s1"]["sig_called_fisher_p"],
         C_SLATE, "n.s."),
        ("Study 3: Yang (2026)\nCD14+ Monocyte IFNG+TNF",
         m3["TUNE IFNG+TNF T0.3 M5"]["rna_s1"]["sig_called_bal_acc"] * 100,
         m3["TUNE IFNG+TNF T0.3 M5"]["rna_s1"]["sig_called_mcc"],
         m3["TUNE IFNG+TNF T0.3 M5"]["rna_s1"]["sig_called_fisher_p"],
         C_TEAL, "p=4.3e-3"),
        ("Study 3: Yang (2026)\nCD14+ Monocyte IFNG (Tuned)",
         m3["TUNE IFNG T0.7 M10"]["rna_s1"]["sig_called_bal_acc"] * 100,
         m3["TUNE IFNG T0.7 M10"]["rna_s1"]["sig_called_mcc"],
         m3["TUNE IFNG T0.7 M10"]["rna_s1"]["sig_called_fisher_p"],
         "#0F766E", "p=9.4e-5"),
    ]

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[4] for r in rows]
    ax1.axvline(50.0, color="#64748B", lw=1.1, ls="--", zorder=1)
    ax1.text(51.5, -0.58, "Chance (50%)", fontsize=7.8, color="#64748B")

    ax1.barh(y, vals, height=0.62, color=cols, alpha=0.9, zorder=2)
    for i, (_, val, mcc, pval, _, tag) in enumerate(rows):
        ax1.text(
            val + 1.5, i, f"{val:.1f}%  (MCC {mcc:+.2f}, {tag})",
            va="center", ha="left", fontsize=7.7,
            fontweight="bold" if (pval < 0.01 and mcc > 0) else "normal",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 144)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Bidirectional Balanced Accuracy (%)")
    ax1.set_title("A. Directional Agreement (Stage-1 [S1])", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel B: Genome-wide Top-200 Enrichment (Baseline vs Tuned) ----
    ax2 = fig.add_subplot(gs[0, 1])
    enr_items = [
        ("Study 2\nPMX\nProteome",
         m2["PMX 0.5 uM"]["BASELINE minimal T0.7 M2"]["stage1"]["enrich_200"],
         m2["PMX 0.5 uM"]["TUNED rich multicell10 T0.3"]["stage1"]["enrich_200"],
         "p=5.8e-3"),
        ("Study 3\nIFNG\nRNA-seq",
         m3["BASE IFNG T0.7 M2 (8192)"]["rna_s1"]["enrich_200"],
         m3["TUNE IFNG T0.7 M10"]["rna_s1"]["enrich_200"],
         "p=1.6e-8"),
        ("Study 3\nIFNG\nProteome",
         m3["BASE IFNG T0.7 M2 (8192)"]["prot_s1"]["enrich_200"],
         m3["TUNE IFNG T0.7 M10"]["prot_s1"]["enrich_200"],
         "p=7.5e-6"),
        ("Study 3\nIFNG+TNF\nProteome",
         m3["BASE IFNG+TNF T0.7 M2"]["prot_s1"]["enrich_200"],
         m3["TUNE IFNG+TNF T0.3 M5"]["prot_s1"]["enrich_200"],
         "p=1.3e-7"),
    ]
    x = np.arange(len(enr_items))
    w = 0.35
    base_v = [e[1] for e in enr_items]
    tune_v = [e[2] for e in enr_items]

    ax2.axhline(1.0, color="#64748B", lw=1.0, ls="--", zorder=1)
    b1 = ax2.bar(x - w / 2, base_v, width=w, color=C_LIGHT, edgecolor="#94A3B8", lw=0.8, label="Baseline (minimal prompt)", zorder=2)
    b2 = ax2.bar(x + w / 2, tune_v, width=w, color=C_TEAL, alpha=0.92, label="Tuned (rich prompt + M=5–10)", zorder=2)

    for i, (_, bv, tv, plbl) in enumerate(enr_items):
        ax2.text(i - w / 2, bv + 0.14, f"{bv:.2f}×", ha="center", va="bottom", fontsize=7.6, color="#475569")
        ax2.text(i + w / 2, tv + 0.14, f"{tv:.2f}×\n({plbl})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")

    ax2.set_xticks(x)
    ax2.set_xticklabels([e[0] for e in enr_items], fontsize=8.3)
    ax2.set_ylim(0, 8.7)
    ax2.set_ylabel("Fold Enrichment in CellGemma Top-200")
    ax2.set_title("B. Genome-Wide Target Enrichment", pad=12)
    rand_line = Line2D([0], [0], color="#64748B", lw=1.0, ls="--", label="Random baseline (1×)")
    ax2.legend(handles=[b1, b2, rand_line], loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---- Panel C: Study 3 CVID Monocyte Flagship Marker Correspondence ----
    ax3 = fig.add_subplot(gs[0, 2])
    cvid_markers = [
        "GBP5", "GBP4", "GBP1", "STAT1", "LGALS3BP",
        "WARS1", "IDO1", "CXCL10", "CXCL9", "SERPING1", "TAP1", "AIM2",
    ]
    ym = np.arange(len(cvid_markers))
    rna_fc = [gt3[g]["gse_rna_log2fc"] or 0.0 for g in cvid_markers]
    prot_fc = [gt3[g]["dep_prot_log2fc"] for g in cvid_markers]
    cg_s1 = [ifng3[g]["stage1_rank_score"] for g in cvid_markers]

    h = 0.27
    ax3.barh(ym - h, rna_fc, height=h, color=C_BLUE, alpha=0.88, label="Published RNA-seq (log2FC)")
    py = [i for i, v in enumerate(prot_fc) if v is not None]
    pv = [v for v in prot_fc if v is not None]
    ax3.barh(np.array(py), pv, height=h, color=C_INDIGO, alpha=0.90, label="Published Proteome (log2FC)")

    ax3_top = ax3.twiny()
    ax3_top.barh(ym + h, cg_s1, height=h, color=C_TEAL, alpha=0.92, label="CellGemma IFNG [S1] score")
    ax3_top.set_xlim(0, 1.30)
    ax3_top.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax3_top.set_xlabel("CellGemma Stage-1 Score (0 to 1)", fontsize=8.6, color="#0F766E", labelpad=5)
    ax3_top.tick_params(axis="x", colors="#0F766E", labelsize=8.3)
    ax3_top.spines["right"].set_visible(False)

    ax3.set_yticks(ym)
    ax3.set_yticklabels(cvid_markers, fontsize=8.4, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(0, 5.8)
    ax3.set_xlabel("Published CVID vs. Control (log2FC)", fontsize=9.2)
    ax3.set_title("C. Study 3 (CVID CD14+) Marker Match", pad=34)
    ax3.spines["right"].set_visible(False)

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_top.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    ax3.text(
        0.985, 0.195,
        "Hallmark recovery (IFNG+TNF):\nIFNG: 35/35 up (+35/−0)\nIFNA: 25/25 up (+25/−0)",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.9),
    )

    for ext in ("png", "svg"):
        out = FIGDIR / f"fig2_cross_paper_correspondence.{ext}"
        fig.savefig(out, dpi=300)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_zub2015()
    make_fig2_cross_paper()
