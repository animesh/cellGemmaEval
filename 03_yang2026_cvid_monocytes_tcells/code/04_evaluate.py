#!/usr/bin/env python3
"""Evaluate CellGemma predictions for Yang et al. (2026) CVID CD14+ monocytes and CD3+ T-cells (RNA-seq + Proteomics)."""

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
PREPDIR = PAPER_DIR / "data" / "prepared"
BASEDIR = PAPER_DIR / "results" / "predictions_baseline"
TUNEDIR = PAPER_DIR / "results" / "predictions_tuned"
ANADIR = PAPER_DIR / "results" / "analysis"
ANADIR.mkdir(parents=True, exist_ok=True)

P4_HALLMARKS = {
    "HALLMARK_IFNG": [
        "GBP1", "GBP4", "GBP5", "STAT1", "STAT2", "IRF1", "IRF7", "CXCL9", "CXCL10",
        "CXCL11", "IDO1", "WARS1", "TAP1", "PSMB9", "PSMB8", "ISG15", "IFIT1", "IFIT2",
        "IFIT3", "OAS1", "OAS2", "OAS3", "MX1", "MX2", "LGALS3BP", "AIM2", "ANKRD22",
        "EPSTI1", "SERPING1", "APOL6", "LAP3", "PARP9", "PARP14", "TRIM22", "IFITM1",
    ],
    "HALLMARK_IFNA": [
        "ISG15", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "IFIT1", "IFIT2", "IFIT3",
        "IFI6", "IFI27", "IFI35", "IFI44", "IFI44L", "RSAD2", "USP18", "HERC5",
        "HERC6", "EPSTI1", "LGALS3BP", "STAT1", "STAT2", "IRF7", "CMPK2", "SIGLEC1",
    ],
    "HALLMARK_TNFA_NFKB": [
        "IL1B", "NFKBIA", "TNFAIP3", "SOD2", "CCL2", "CCL3", "CCL4", "CXCL2", "CXCL3",
        "CXCL8", "TNF", "IL6", "PTGS2", "NFKB1", "NFKB2", "RELB", "ICAM1", "TRAF1",
        "BIRC3", "BCL2A1", "IER3", "GADD45B", "TNFAIP2", "TNFAIP6", "CD83", "ZC3H12A",
    ],
}


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson_r(rx, ry)


def fisher_exact_2x2(tp: int, fn: int, fp: int, tn: int) -> float:
    n = tp + fn + fp + tn
    if n == 0:
        return 1.0
    r1, c1 = tp + fn, tp + fp

    def logC(a: int, b: int) -> float:
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    def hyper_p(k: int) -> float:
        return math.exp(logC(r1, k) + logC(n - r1, c1 - k) - logC(n, c1))

    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    p_obs = hyper_p(tp)
    return min(1.0, sum(hyper_p(k) for k in range(lo, hi + 1) if hyper_p(k) <= p_obs * (1.0 + 1e-12)))


def hypergeom_sf(k: int, M: int, n_pos: int, N_draw: int) -> float:
    def logC(a: int, b: int) -> float:
        if b < 0 or b > a:
            return float("-inf")
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    hi = min(n_pos, N_draw)
    return min(1.0, sum(math.exp(logC(n_pos, x) + logC(M - n_pos, N_draw - x) - logC(M, N_draw)) for x in range(k, hi + 1)))


def roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    i, n = 0, len(scores)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_tsv(path: Path) -> Dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            g = r["gene"].upper()
            out[g] = {k: (float(v) if v not in ("", None) else None) for k, v in r.items() if k != "gene"}
    return out


def score_column(pred: Dict[str, dict], g: str, mode: str) -> float:
    d = pred[g]
    if mode == "stage1_rank":
        if "stage1_rank_score" in d and d["stage1_rank_score"] is not None:
            return d["stage1_rank_score"]
        return ((d.get("up_votes", 0) or 0) - (d.get("down_votes", 0) or 0)) / float(d.get("n_reps", 1) or 1)
    return d.get(mode, 0.0) or 0.0


def eval_m33(
    pred: Dict[str, dict],
    gt: Dict[str, dict],
    gt_fc_col: str,
    sig_mask_fn,
    score_mode: str = "stage1_rank",
    full_pred_universe: bool = False,
) -> dict:
    """Evaluate prioritization (AUC, Top-200 enrichment) and directional agreement (D_match, BalAcc, MCC, Fisher p).

    When full_pred_universe=True (used for MOESM4 proteomics where only DEPs are reported in the supplement),
    enrichment and ROC-AUC are computed over the full Parse prediction gene universe (~18,330 genes), while
    directional metrics are computed over the overlapping significant proteins.
    """
    if full_pred_universe:
        univ = sorted(pred.keys())
        s_univ = np.array([score_column(pred, g, score_mode) for g in univ], dtype=np.float64)
        sig_univ = np.array([g in gt and gt[g].get(gt_fc_col) is not None and sig_mask_fn(gt[g]) for g in univ], dtype=bool)
    else:
        univ = [g for g in pred if g in gt and gt[g].get(gt_fc_col) is not None]
        s_univ = np.array([score_column(pred, g, score_mode) for g in univ], dtype=np.float64)
        sig_univ = np.array([sig_mask_fn(gt[g]) for g in univ], dtype=bool)

    auc_deg = roc_auc_binary(sig_univ, np.abs(s_univ))
    top200_idx = np.argsort(np.abs(s_univ))[::-1][:200]
    top200_hits = int(sig_univ[top200_idx].sum())
    expected_hits = 200.0 * float(sig_univ.mean()) if len(sig_univ) > 0 else 0.0
    enrich_200 = (top200_hits / expected_hits) if expected_hits > 0 else float("nan")
    p_top200 = hypergeom_sf(top200_hits, len(univ), int(sig_univ.sum()), min(200, len(univ))) if len(univ) > 0 else 1.0

    sig_genes = [g for g, is_sig in zip(univ, sig_univ) if is_sig]
    y_sig = np.array([gt[g][gt_fc_col] for g in sig_genes], dtype=np.float64)
    s_sig = np.array([score_column(pred, g, score_mode) for g in sig_genes], dtype=np.float64)
    order_abs = np.argsort(np.abs(y_sig))[::-1]

    def directional_stats(idxs: np.ndarray):
        sub_c = idxs[s_sig[idxs] != 0.0]
        if len(sub_c) == 0:
            return {"n": len(idxs), "n_called": 0, "dmatch": float("nan"), "bal_acc": float("nan"), "mcc": 0.0, "fisher_p": 1.0, "rho": float("nan"), "called_rho": float("nan")}
        p_up, y_up = s_sig[sub_c] > 0, y_sig[sub_c] > 0
        tp, fn = int((p_up & y_up).sum()), int((~p_up & y_up).sum())
        fp, tn = int((p_up & ~y_up).sum()), int((~p_up & ~y_up).sum())
        dmatch = (tp + tn) / float(len(sub_c))
        tpr = tp / float(tp + fn) if (tp + fn) else float("nan")
        tnr = tn / float(tn + fp) if (tn + fp) else float("nan")
        bal = 0.5 * (tpr + tnr) if (math.isfinite(tpr) and math.isfinite(tnr)) else float("nan")
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
        return {
            "n": len(idxs), "n_called": len(sub_c), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "dmatch": dmatch, "bal_acc": bal, "mcc": mcc, "fisher_p": fisher_exact_2x2(tp, fn, fp, tn),
            "rho": spearman_r(s_sig[idxs], y_sig[idxs]) if len(idxs) >= 3 else float("nan"),
            "called_rho": spearman_r(s_sig[sub_c], y_sig[sub_c]) if len(sub_c) >= 3 else float("nan"),
        }

    all_sig_dir = directional_stats(np.arange(len(sig_genes)))
    return {
        "n_universe": len(univ),
        "n_sig": len(sig_genes),
        "gt_sig_frac_up": float(np.mean(y_sig > 0)) if len(y_sig) > 0 else float("nan"),
        "n_sig_called": all_sig_dir["n_called"],
        "roc_auc": auc_deg,
        "top200_hits": top200_hits,
        "enrich_200": enrich_200,
        "p_top200": p_top200,
        "sig_rho": all_sig_dir["rho"],
        "sig_called_rho": all_sig_dir["called_rho"],
        "sig_called_dmatch": all_sig_dir["dmatch"],
        "sig_called_bal_acc": all_sig_dir["bal_acc"],
        "sig_called_mcc": all_sig_dir["mcc"],
        "sig_called_fisher_p": all_sig_dir["fisher_p"],
        "tp": all_sig_dir.get("tp", 0), "fn": all_sig_dir.get("fn", 0),
        "fp": all_sig_dir.get("fp", 0), "tn": all_sig_dir.get("tn", 0),
        "top100": directional_stats(order_abs[: min(100, len(order_abs))]),
    }


def pathway_summary(pred: Dict[str, dict], panels: Dict[str, List[str]], score_mode: str = "stage1_rank") -> Dict[str, Tuple[float, int, int]]:
    out = {}
    for name, glist in panels.items():
        vals = [score_column(pred, g, score_mode) for g in glist if g in pred]
        out[name] = (float(np.mean(vals)) if vals else 0.0, sum(1 for v in vals if v > 0), sum(1 for v in vals if v < 0))
    return out


def print_row(label: str, m: dict, rep_r=None):
    rr = f"{rep_r:.2f}" if rep_r is not None else "  - "
    dm_all = f"{m['sig_called_dmatch']*100:5.1f}%" if math.isfinite(m["sig_called_dmatch"]) else "   NA "
    bal_all = f"{m['sig_called_bal_acc']*100:5.1f}%" if math.isfinite(m["sig_called_bal_acc"]) else "   NA "
    print(
        f"  {label:30s} | rep={rr} | AUC={m['roc_auc']:.3f} | top200={m['top200_hits']:2d}({m['enrich_200']:4.2f}x,p={m['p_top200']:.2e}) | "
        f"Dm={dm_all}(bal={bal_all},MCC={m['sig_called_mcc']:+.3f},p={m['sig_called_fisher_p']:.2e},n={m['n_sig_called']:3d})"
    )


def main():
    print("YANG ET AL. (2026) CVID — CD14+ MONOCYTES & CD3+ T-CELLS (RNA-seq + Proteomics)")
    gt4 = load_tsv(PREPDIR / "paper4_cd14_gt.tsv")

    entries = [
        ("BASE IFNG T0.7 M2 (8192)", BASEDIR / "cd14_IFNG_ensemble.tsv", BASEDIR / "cd14_IFNG_summary.json"),
        ("TUNE IFNG T0.0 M1 (greedy)", TUNEDIR / "p4_cd14_IFNG_T00_M1.tsv", TUNEDIR / "p4_cd14_IFNG_T00_M1_summary.json"),
        ("TUNE IFNG T0.3 M5", TUNEDIR / "p4_cd14_IFNG_T03_M5.tsv", TUNEDIR / "p4_cd14_IFNG_T03_M5_summary.json"),
        ("TUNE IFNG T0.7 M10", TUNEDIR / "p4_cd14_IFNG_T07_M10.tsv", TUNEDIR / "p4_cd14_IFNG_T07_M10_summary.json"),
        ("BASE TNF T0.7 M2 (8192)", BASEDIR / "cd14_TNF_ensemble.tsv", BASEDIR / "cd14_TNF_summary.json"),
        ("TUNE TNF T0.0 M1 (greedy)", TUNEDIR / "p4_cd14_TNF_T00_M1.tsv", TUNEDIR / "p4_cd14_TNF_T00_M1_summary.json"),
        ("TUNE TNF T0.3 M5", TUNEDIR / "p4_cd14_TNF_T03_M5.tsv", TUNEDIR / "p4_cd14_TNF_T03_M5_summary.json"),
        ("TUNE TNF T0.7 M10", TUNEDIR / "p4_cd14_TNF_T07_M10.tsv", TUNEDIR / "p4_cd14_TNF_T07_M10_summary.json"),
        ("BASE IFNG+TNF T0.7 M2", BASEDIR / "cd14_IFNG_TNF_combo_ensemble.tsv", BASEDIR / "cd14_IFNG_TNF_combo_summary.json"),
        ("TUNE IFNG+TNF T0.0 M1", TUNEDIR / "p4_cd14_IFNG_TNF_T00_M1.tsv", TUNEDIR / "p4_cd14_IFNG_TNF_T00_M1_summary.json"),
        ("TUNE IFNG+TNF T0.3 M5", TUNEDIR / "p4_cd14_IFNG_TNF_T03_M5.tsv", TUNEDIR / "p4_cd14_IFNG_TNF_T03_M5_summary.json"),
        ("TUNE IFNG+TNF T0.7 M10", TUNEDIR / "p4_cd14_IFNG_TNF_T07_M10.tsv", TUNEDIR / "p4_cd14_IFNG_TNF_T07_M10_summary.json"),
        ("TUNE TRIPLE(G+A+T) T0.3 M5", TUNEDIR / "p4_cd14_TRIPLE_T03_M5.tsv", TUNEDIR / "p4_cd14_TRIPLE_T03_M5_summary.json"),
        ("TUNE TRIPLE(G+A+T) T0.7 M5", TUNEDIR / "p4_cd14_TRIPLE_T07_M5.tsv", TUNEDIR / "p4_cd14_TRIPLE_T07_M5_summary.json"),
    ]

    results = {}
    print("\n--- CD14+ vs MOESM2 RNA-seq DEGs (85.2% UP; |FC|<=10) ---")
    sig_rna_fn = lambda r: (r.get("deg_rna_log2fc") is not None and abs(r["deg_rna_log2fc"]) <= 10.0)
    for label, tsv_p, sum_p in entries:
        if not tsv_p.exists():
            continue
        pred = load_tsv(tsv_p)
        rep_r = json.load(open(sum_p)).get("mean_pairwise_residual_r") if sum_p.exists() else None
        m_s1 = eval_m33(pred, gt4, "gse_rna_log2fc", sig_rna_fn, score_mode="stage1_rank", full_pred_universe=False)
        m_s2 = eval_m33(pred, gt4, "gse_rna_log2fc", sig_rna_fn, score_mode="residual_delta_mean", full_pred_universe=False)
        pw = pathway_summary(pred, P4_HALLMARKS, "stage1_rank")
        results[label] = {"rep_r": rep_r, "rna_s1": m_s1, "rna_s2": m_s2, "pathways": pw}
        print_row(f"{label} [S1]", m_s1, rep_r)
        print_row(f"{label} [S2]", m_s2, rep_r)

    print("\n--- CD14+ vs MOESM4 Proteomics DEPs (FDR<=0.20, 98.1% UP; genome-wide AUC/top200 over 18,330 Parse genes) ---")
    sig_prot_fn = lambda r: (r.get("dep_prot_log2fc") is not None)
    for label, tsv_p, sum_p in entries:
        if not tsv_p.exists():
            continue
        pred = load_tsv(tsv_p)
        rep_r = json.load(open(sum_p)).get("mean_pairwise_residual_r") if sum_p.exists() else None
        m_p1 = eval_m33(pred, gt4, "dep_prot_log2fc", sig_prot_fn, score_mode="stage1_rank", full_pred_universe=True)
        m_p2 = eval_m33(pred, gt4, "dep_prot_log2fc", sig_prot_fn, score_mode="residual_delta_mean", full_pred_universe=True)
        results[label]["prot_s1"] = m_p1
        results[label]["prot_s2"] = m_p2
        print_row(f"{label} [S1]", m_p1, rep_r)

    # Also evaluate CD3+ T-cells baseline
    cd3_tsv = BASEDIR / "cd3_IFNG_ensemble.tsv"
    if cd3_tsv.exists():
        print("\n--- CD3+ T-Cells Baseline (IFNG) vs MOESM2 RNA & MOESM4 Proteomics ---")
        gt3 = load_tsv(PREPDIR / "paper4_cd3_gt.tsv")
        pred3 = load_tsv(cd3_tsv)
        rep_r3 = json.load(open(BASEDIR / "cd3_IFNG_summary.json")).get("mean_pairwise_residual_r")
        m3_rna = eval_m33(pred3, gt3, "gse_rna_log2fc", sig_rna_fn, score_mode="stage1_rank", full_pred_universe=False)
        m3_prot = eval_m33(pred3, gt3, "dep_prot_log2fc", sig_prot_fn, score_mode="stage1_rank", full_pred_universe=True)
        results["BASE CD3+ IFNG T0.7 M2"] = {"rep_r": rep_r3, "rna_s1": m3_rna, "prot_s1": m3_prot}
        print_row("CD3+ BASE IFNG RNA [S1]", m3_rna, rep_r3)
        print_row("CD3+ BASE IFNG Prot [S1]", m3_prot, rep_r3)

    out_json = ANADIR / "tuned_eval_p4.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
