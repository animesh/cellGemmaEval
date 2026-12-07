#!/usr/bin/env python3
"""Compare CellGemma Melphalan predictions against Zub et al. (2015) transcriptome (GSE60970 / S2) and proteome (S1 SILAC)."""

import csv
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
PREPDIR = PAPER_DIR / "data" / "prepared"
PREDDIR = PAPER_DIR / "results" / "predictions"
ANADIR = PAPER_DIR / "results" / "analysis"
ANADIR.mkdir(parents=True, exist_ok=True)

HALLMARK_PANELS = {
    "AKR1C_family": ["AKR1C1", "AKR1C2", "AKR1C3", "AKR1C4"],
    "Warburg_Glycolysis_PPP": [
        "LDHA", "G6PD", "HK1", "HK2", "GPI", "PFKP", "ALDOA", "TPI1",
        "GAPDH", "PGK1", "PGAM1", "ENO1", "PKM", "TKT", "PGD", "SLC16A3",
    ],
    "TCA_OXPHOS": [
        "CS", "ACO2", "IDH2", "IDH3A", "MDH2", "SDHA", "SDHB", "FH",
        "ATP5F1A", "ATP5F1B", "COX5A", "NDUFS1", "UQCRC1", "UQCRC2", "VDAC1",
    ],
    "Oxidative_Stress_NRF2": [
        "NFE2L2", "HMOX1", "NQO1", "GCLC", "GCLM", "TXNRD1", "SOD2",
        "PRDX1", "GSR", "GPX1", "FTL", "FTH1",
    ],
    "IL8_VEGF_mTORC2_MYC": [
        "CXCL8", "IL8", "VEGFA", "MYC", "SGK1", "PTEN", "TSC1", "TSC2",
        "AKT1", "MTOR", "STAT3", "MAPK14", "MAPK9",
    ],
    "DNA_Damage_Repair_ICL": [
        "CDKN1A", "MDM2", "GADD45A", "BBC3", "TP53", "BRCA1", "BRCA2",
        "FANCD2", "PARP1", "APEX1", "XRCC1", "RAD51",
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


def load_ground_truth() -> Dict[str, dict]:
    gt = {}
    with open(PREPDIR / "zub2015_ground_truth.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = row["gene"].upper()
            gt[g] = {k: (float(v) if v != "" else None) for k, v in row.items() if k != "gene"}
    return gt


def load_prediction(path: Path) -> Dict[str, dict]:
    pred = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = row["gene"].upper()
            up_v = int(row["up_votes"])
            dn_v = int(row["down_votes"])
            n_r = int(row["n_reps"])
            pred[g] = {
                "control_expr": float(row["control_expr"]),
                "baseline_expr": float(row["baseline_expr"]),
                "pred_expr_mean": float(row["pred_expr_mean"]),
                "pred_lfc_mean": float(row["pred_lfc_mean"]),
                "residual_delta_mean": float(row["residual_delta_mean"]),
                "stage1_vote_score": (up_v - dn_v) / float(max(1, n_r)),
                "up_votes": up_v,
                "down_votes": dn_v,
                "n_reps": n_r,
            }
    return pred


def eval_pair(
    pred: Dict[str, dict],
    gt: Dict[str, dict],
    gt_col: str,
    pred_col: str = "pred_lfc_mean",
    deg_thresh: float = 0.3219,
) -> dict:
    common = [g for g in pred if g in gt and gt[g].get(gt_col) is not None]
    px = np.array([pred[g][pred_col] for g in common], dtype=np.float64)
    gy = np.array([gt[g][gt_col] for g in common], dtype=np.float64)

    all_pearson = pearson_r(px, gy)
    all_spearman = spearman_r(px, gy)

    if pred_col == "stage1_vote_score":
        called_mask = px != 0.0
    else:
        called_mask = np.array([pred[g]["residual_delta_mean"] != 0.0 for g in common])
    called_n = int(called_mask.sum())

    deg_mask = np.abs(gy) >= deg_thresh
    deg_n = int(deg_mask.sum())

    both_mask = called_mask & deg_mask
    both_n = int(both_mask.sum())

    if both_n > 0:
        p_up = px[both_mask] > 0
        y_up = gy[both_mask] > 0
        tp, fn = int((p_up & y_up).sum()), int((~p_up & y_up).sum())
        fp, tn = int((p_up & ~y_up).sum()), int((~p_up & ~y_up).sum())
        both_sign_acc = (tp + tn) / float(both_n)
        tpr = tp / float(tp + fn) if (tp + fn) else float("nan")
        tnr = tn / float(tn + fp) if (tn + fp) else float("nan")
        both_bal_acc = 0.5 * (tpr + tnr) if (math.isfinite(tpr) and math.isfinite(tnr)) else float("nan")
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        both_mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
        both_fisher_p = fisher_exact_2x2(tp, fn, fp, tn)
    else:
        tp = fn = fp = tn = 0
        both_sign_acc = both_bal_acc = float("nan")
        both_mcc = 0.0
        both_fisher_p = 1.0

    return {
        "n_all": len(common),
        "all_pearson": all_pearson,
        "all_spearman": all_spearman,
        "n_called": called_n,
        "called_pearson": pearson_r(px[called_mask], gy[called_mask]) if called_n >= 3 else float("nan"),
        "called_spearman": spearman_r(px[called_mask], gy[called_mask]) if called_n >= 3 else float("nan"),
        "called_sign_acc": float(np.mean(np.sign(px[called_mask]) == np.sign(gy[called_mask]))) if called_n > 0 else float("nan"),
        "n_deg": deg_n,
        "deg_gt_frac_up": float(np.mean(gy[deg_mask] > 0)) if deg_n > 0 else float("nan"),
        "deg_pearson": pearson_r(px[deg_mask], gy[deg_mask]) if deg_n >= 3 else float("nan"),
        "deg_spearman": spearman_r(px[deg_mask], gy[deg_mask]) if deg_n >= 3 else float("nan"),
        "deg_sign_acc": float(np.mean(np.sign(px[deg_mask]) == np.sign(gy[deg_mask]))) if deg_n > 0 else float("nan"),
        "n_both_called_deg": both_n,
        "both_tp": tp, "both_fn": fn, "both_fp": fp, "both_tn": tn,
        "both_pearson": pearson_r(px[both_mask], gy[both_mask]) if both_n >= 3 else float("nan"),
        "both_spearman": spearman_r(px[both_mask], gy[both_mask]) if both_n >= 3 else float("nan"),
        "both_sign_acc": both_sign_acc,
        "both_bal_acc": both_bal_acc,
        "both_mcc": both_mcc,
        "both_fisher_p": both_fisher_p,
    }


def main() -> None:
    gt = load_ground_truth()
    pred_files = sorted(PREDDIR.glob("*_ensemble.tsv"))
    if not pred_files:
        print("No prediction files found in", PREDDIR)
        return

    gt_targets = [
        ("Acute mRNA (8226_T vs 8226_C, GSE60970)", "gse_acute_sens_log2fc"),
        ("Acute mRNA in LR5 (LR5_T vs LR5_C, GSE60970)", "gse_acute_res_log2fc"),
        ("Chronic mRNA (LR5_C vs 8226_C, GSE60970)", "gse_chronic_lr5_vs_sens_log2fc"),
        ("Chronic mRNA DEGs (S2_Table LrC-C)", "s2_lrc_c_log2fc"),
        ("Chronic Proteome (S1 SILAC LR5/8226)", "s1_silac_log2fc"),
    ]

    all_metrics = {}
    for pf in pred_files:
        cond = pf.stem.replace("_ensemble", "")
        pred = load_prediction(pf)
        all_metrics[cond] = {}
        print(f"\n=== CONDITION: {cond} ===")
        for label, col in gt_targets:
            m_s1 = eval_pair(pred, gt, col, pred_col="stage1_vote_score")
            m_lfc = eval_pair(pred, gt, col, pred_col="pred_lfc_mean")
            m_res = eval_pair(pred, gt, col, pred_col="residual_delta_mean")
            all_metrics[cond][col] = {"stage1_vote": m_s1, "pred_lfc": m_lfc, "residual_delta": m_res}
            print(
                f"  vs {label:42s} | [S1] both(n={m_s1['n_both_called_deg']:4d}) sign={m_s1['both_sign_acc']*100:5.1f}% "
                f"bal={m_s1['both_bal_acc']*100:5.1f}% MCC={m_s1['both_mcc']:+.3f} p={m_s1['both_fisher_p']:.2e} rho={m_s1['both_spearman']:+.3f} | "
                f"[S2 lfc] all_r={m_lfc['all_pearson']:+.3f} sign={m_lfc['both_sign_acc']*100:5.1f}%"
            )

    hallmark_path = ANADIR / "hallmark_pathway_comparison.tsv"
    preds_by_cond = {pf.stem.replace("_ensemble", ""): load_prediction(pf) for pf in pred_files}
    cond_names = sorted(preds_by_cond.keys())

    with open(hallmark_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        hdr = [
            "pathway", "gene",
            "actual_acute_sens_mRNA_log2FC",
            "actual_chronic_LR5_mRNA_log2FC",
            "actual_S2_mRNA_log2FC",
            "actual_S1_SILAC_prot_log2FC",
        ]
        for c in cond_names:
            hdr += [f"{c}_lfc", f"{c}_res", f"{c}_votes"]
        w.writerow(hdr)

        for pathway, gene_list in HALLMARK_PANELS.items():
            for g in gene_list:
                g_gt = gt.get(g, {})
                row = [
                    pathway, g,
                    f"{g_gt['gse_acute_sens_log2fc']:.3f}" if g_gt.get("gse_acute_sens_log2fc") is not None else "",
                    f"{g_gt['gse_chronic_lr5_vs_sens_log2fc']:.3f}" if g_gt.get("gse_chronic_lr5_vs_sens_log2fc") is not None else "",
                    f"{g_gt['s2_lrc_c_log2fc']:.3f}" if g_gt.get("s2_lrc_c_log2fc") is not None else "",
                    f"{g_gt['s1_silac_log2fc']:.3f}" if g_gt.get("s1_silac_log2fc") is not None else "",
                ]
                for c in cond_names:
                    p = preds_by_cond[c].get(g)
                    if p:
                        votes = f"+{p['up_votes']}/-{p['down_votes']}"
                        row += [f"{p['pred_lfc_mean']:.4f}", f"{p['residual_delta_mean']:.4f}", votes]
                    else:
                        row += ["", "", ""]
                w.writerow(row)

    with open(ANADIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved {ANADIR / 'metrics_summary.json'} and {hallmark_path}")


if __name__ == "__main__":
    main()
