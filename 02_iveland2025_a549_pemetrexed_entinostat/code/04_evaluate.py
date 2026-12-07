#!/usr/bin/env python3
"""Evaluate baseline and tuned CellGemma predictions for Iveland et al. (2025) using Section M.3.3, Fisher/MCC & Hallmark metrics."""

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

P1_HALLMARKS = {
    "PYRIMIDINE_FOLATE": ["TYMS", "DHFR", "RRM1", "RRM2", "TK1", "DUT", "GART", "ATIC", "UMPS", "CTPS1", "DHODH"],
    "CELL_CYCLE_S_G2M": ["MKI67", "TOP2A", "PCLAF", "PCNA", "CDK1", "CCNB1", "CCNA2", "CDC20", "AURKA", "AURKB", "BIRC5", "MCM2", "MCM4", "MCM6"],
    "P53_DNA_DAMAGE": ["CDKN1A", "MDM2", "GADD45A", "FDXR", "BBC3", "BAX", "DDB2", "RRM2B", "TP53I3", "BTG2", "TNFRSF10B", "TNFRSF10D"],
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


def eval_m33(pred: Dict[str, dict], gt: Dict[str, dict], gt_fc_col: str, sig_mask_fn, score_mode: str = "stage1_rank") -> dict:
    common = [g for g in pred if g in gt and gt[g].get(gt_fc_col) is not None]
    y = np.array([gt[g][gt_fc_col] for g in common], dtype=np.float64)
    s = np.array([score_column(pred, g, score_mode) for g in common], dtype=np.float64)
    sig = np.array([sig_mask_fn(gt[g]) for g in common], dtype=bool)
    called = s != 0.0

    auc_deg = roc_auc_binary(sig, np.abs(s))
    top200_idx = np.argsort(np.abs(s))[::-1][:200]
    top200_hits = int(sig[top200_idx].sum())
    expected_hits = 200.0 * float(sig.mean()) if len(sig) > 0 else 0.0
    enrich_200 = (top200_hits / expected_hits) if expected_hits > 0 else float("nan")
    p_top200 = hypergeom_sf(top200_hits, len(common), int(sig.sum()), min(200, len(common))) if len(common) > 0 else 1.0

    sig_indices = np.where(sig)[0]
    sig_sorted = sig_indices[np.argsort(np.abs(y[sig_indices]))[::-1]]

    def directional_stats(idxs: np.ndarray):
        sub_c = idxs[s[idxs] != 0.0]
        if len(sub_c) == 0:
            return {"n": len(idxs), "n_called": 0, "dmatch": float("nan"), "bal_acc": float("nan"), "mcc": 0.0, "fisher_p": 1.0, "rho": float("nan")}
        p_up, y_up = s[sub_c] > 0, y[sub_c] > 0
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
            "rho": spearman_r(s[idxs], y[idxs]) if len(idxs) >= 3 else float("nan"),
            "called_rho": spearman_r(s[sub_c], y[sub_c]) if len(sub_c) >= 3 else float("nan"),
        }

    all_sig_dir = directional_stats(sig_indices)
    return {
        "n_all": len(common),
        "n_sig": int(sig.sum()),
        "gt_sig_frac_up": float(np.mean(y[sig] > 0)) if sig.sum() > 0 else float("nan"),
        "n_sig_called": all_sig_dir["n_called"],
        "roc_auc": auc_deg,
        "top200_hits": top200_hits,
        "enrich_200": enrich_200,
        "p_top200": p_top200,
        "sig_rho": all_sig_dir["rho"],
        "sig_called_rho": all_sig_dir.get("called_rho", float("nan")),
        "sig_called_dmatch": all_sig_dir["dmatch"],
        "sig_called_bal_acc": all_sig_dir["bal_acc"],
        "sig_called_mcc": all_sig_dir["mcc"],
        "sig_called_fisher_p": all_sig_dir["fisher_p"],
        "top100": directional_stats(sig_sorted[: min(100, len(sig_sorted))]),
    }


def pathway_summary(pred: Dict[str, dict], panels: Dict[str, List[str]], score_mode: str = "stage1_rank") -> Dict[str, Tuple[float, int, int]]:
    out = {}
    for name, glist in panels.items():
        vals = [score_column(pred, g, score_mode) for g in glist if g in pred]
        out[name] = (float(np.mean(vals)) if vals else 0.0, sum(1 for v in vals if v > 0), sum(1 for v in vals if v < 0))
    return out


def print_row(label: str, m: dict, rep_r=None):
    rr = f"{rep_r:.2f}" if rep_r is not None else "  - "
    t100 = m["top100"]
    dm100 = f"{t100['dmatch']*100:5.1f}%" if math.isfinite(t100["dmatch"]) else "   NA "
    dm_all = f"{m['sig_called_dmatch']*100:5.1f}%" if math.isfinite(m["sig_called_dmatch"]) else "   NA "
    bal_all = f"{m['sig_called_bal_acc']*100:5.1f}%" if math.isfinite(m["sig_called_bal_acc"]) else "   NA "
    print(
        f"  {label:32s} | rep={rr} | top200={m['top200_hits']:2d}({m['enrich_200']:4.2f}x,p={m['p_top200']:.2e}) | "
        f"DE_rho={m['sig_rho']:+.3f}(c={m['sig_called_rho']:+.3f}) | top100_Dm={dm100}(n={t100['n_called']:2d}) | "
        f"allSig_Dm={dm_all}(bal={bal_all},MCC={m['sig_called_mcc']:+.3f},p={m['sig_called_fisher_p']:.2e},n={m['n_sig_called']:3d})"
    )


def main():
    print("IVELAND ET AL. (2025) A549 — BEFORE vs AFTER TUNING (vs MOESM6 LFQ Proteome p<0.05, |log2FC|>=0.5)")
    gt1 = load_tsv(PREPDIR / "paper1_proteome_gt.tsv")

    groups = [
        ("PMX 0.5 uM", "log2fc_pmx", "p_pmx", [
            ("BASELINE minimal T0.7 M2", BASEDIR / "a549_pmx_0.5uM_ensemble.tsv", BASEDIR / "a549_pmx_0.5uM_summary.json"),
            ("TUNED rich T0.0 M1 (greedy)", TUNEDIR / "p1_pmx_rich_T00_M1.tsv", TUNEDIR / "p1_pmx_rich_T00_M1_summary.json"),
            ("TUNED rich T0.3 M5", TUNEDIR / "p1_pmx_rich_T03_M5.tsv", TUNEDIR / "p1_pmx_rich_T03_M5_summary.json"),
            ("TUNED rich T0.7 M10", TUNEDIR / "p1_pmx_rich_T07_M10.tsv", TUNEDIR / "p1_pmx_rich_T07_M10_summary.json"),
            ("TUNED rich multicell10 T0.3", TUNEDIR / "p1_pmx_rich_multicell10_T03.tsv", TUNEDIR / "p1_pmx_rich_multicell10_T03_summary.json"),
        ]),
        ("MS-275 (Entinostat) 5 uM", "log2fc_ms275", "p_ms275", [
            ("BASELINE minimal T0.7 M2", BASEDIR / "a549_ms275_5uM_ensemble.tsv", BASEDIR / "a549_ms275_5uM_summary.json"),
            ("TUNED rich T0.0 M1 (greedy)", TUNEDIR / "p1_ms275_rich_T00_M1.tsv", TUNEDIR / "p1_ms275_rich_T00_M1_summary.json"),
            ("TUNED rich T0.3 M5", TUNEDIR / "p1_ms275_rich_T03_M5.tsv", TUNEDIR / "p1_ms275_rich_T03_M5_summary.json"),
            ("TUNED rich T0.7 M10", TUNEDIR / "p1_ms275_rich_T07_M10.tsv", TUNEDIR / "p1_ms275_rich_T07_M10_summary.json"),
            ("TUNED rich multicell10 T0.3", TUNEDIR / "p1_ms275_rich_multicell10_T03.tsv", TUNEDIR / "p1_ms275_rich_multicell10_T03_summary.json"),
        ]),
        ("PMX + MS-275 Combo", "log2fc_combo", "p_combo", [
            ("BASELINE minimal T0.7 M2", BASEDIR / "a549_pmx_ms275_combo_ensemble.tsv", BASEDIR / "a549_pmx_ms275_combo_summary.json"),
            ("TUNED rich T0.0 M1 (greedy)", TUNEDIR / "p1_combo_rich_T00_M1.tsv", TUNEDIR / "p1_combo_rich_T00_M1_summary.json"),
            ("TUNED rich T0.3 M5", TUNEDIR / "p1_combo_rich_T03_M5.tsv", TUNEDIR / "p1_combo_rich_T03_M5_summary.json"),
            ("TUNED rich T0.7 M10", TUNEDIR / "p1_combo_rich_T07_M10.tsv", TUNEDIR / "p1_combo_rich_T07_M10_summary.json"),
        ]),
    ]

    results = {}
    for gname, fc_col, p_col, entries in groups:
        print(f"\n--- {gname} ---")
        sig_fn = lambda r, fc=fc_col, pc=p_col: (r.get(pc) is not None and r[pc] < 0.05 and abs(r[fc]) >= 0.5)
        results[gname] = {}
        for label, tsv_p, sum_p in entries:
            if not tsv_p.exists():
                continue
            pred = load_tsv(tsv_p)
            rep_r = json.load(open(sum_p)).get("mean_pairwise_residual_r") if sum_p.exists() else None
            m_s1 = eval_m33(pred, gt1, fc_col, sig_fn, score_mode="stage1_rank")
            m_s2 = eval_m33(pred, gt1, fc_col, sig_fn, score_mode="residual_delta_mean")
            pw = pathway_summary(pred, P1_HALLMARKS, "stage1_rank")
            results[gname][label] = {"rep_r": rep_r, "stage1": m_s1, "stage2_res": m_s2, "pathways": pw}
            print_row(f"{label} [S1]", m_s1, rep_r)
            print_row(f"{label} [S2]", m_s2, rep_r)

    out_json = ANADIR / "tuned_eval_p1.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
