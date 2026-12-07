#!/usr/bin/env python3
"""Run multi-replicate CellGemma predictions for Zub et al. (2015) RPMI8226 Melphalan study."""

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CODE_DIR = Path(__file__).resolve().parent
PAPER_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import cellgemmaRun as cg

PREPDIR = PAPER_DIR / "data" / "prepared"
PREDDIR = PAPER_DIR / "results" / "predictions"
PREDDIR.mkdir(parents=True, exist_ok=True)

MELPHALAN_SMILES = "C1=CC(=CC=C1C[C@@H](C(=O)O)N)N(CCCl)CCCl"


def load_l1000_baseline_from_gt(gt_path: Path, col: str, mean_deltas: Dict[str, float]):
    """Build log2 above-floor baseline aligned to l1000 bulk ExpressionDecoder."""
    raw = {}
    with open(gt_path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            v = row.get(col, "")
            if v:
                raw[row["gene"].upper()] = float(v)
    vals = np.array(list(raw.values()), dtype=np.float64)
    floor = float(np.percentile(vals, 10))
    genes = sorted(mean_deltas.keys())
    ctrl_expr = np.array([max(0.0, raw.get(g, floor) - floor) for g in genes], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def run_condition(
    model,
    tokenizer,
    cond_name: str,
    dataset: str,
    genes: List[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder,
    concentration: str,
    seeds: List[int],
    max_new_tokens: int = 8192,
    temperature: float = 0.7,
) -> None:
    pert_text = cg.format_drug_perturbation("Melphalan", MELPHALAN_SMILES, concentration)
    prompt = cg.build_prompt(pert_text, genes, ctrl_expr, baseline)

    all_lfc, all_res, all_pred = [], [], []
    up_counts: Dict[str, int] = {}
    down_counts: Dict[str, int] = {}
    rep_meta = []

    t0 = time.time()
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ts = time.time()
        resp = cg.generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        pred_expr, pred_lfc, res_vec, up_genes, down_genes = cg.reconstruct_expression(
            response_text=resp,
            gene_names=genes,
            ctrl_expr=ctrl_expr,
            baseline=baseline,
            decoder=decoder,
        )
        dt = time.time() - ts
        all_pred.append(pred_expr)
        all_lfc.append(pred_lfc)
        all_res.append(res_vec)
        for g in set(up_genes):
            up_counts[g] = up_counts.get(g, 0) + 1
        for g in set(down_genes):
            down_counts[g] = down_counts.get(g, 0) + 1
        rep_meta.append({
            "seed": seed,
            "elapsed_sec": round(dt, 1),
            "n_up": len(up_genes),
            "n_down": len(down_genes),
            "top_up": up_genes[:15],
            "top_down": down_genes[:15],
        })
        print(
            f"  [{cond_name}] seed={seed}: +{len(up_genes)} up, -{len(down_genes)} down ({dt:.1f}s)",
            flush=True,
        )

    mean_pred = np.mean(all_pred, axis=0)
    mean_lfc = np.mean(all_lfc, axis=0)
    mean_res = np.mean(all_res, axis=0)

    pair_r = []
    for i in range(len(all_res)):
        for j in range(i + 1, len(all_res)):
            r = float(np.corrcoef(all_res[i], all_res[j])[0, 1])
            if np.isfinite(r):
                pair_r.append(r)

    tsv_path = PREDDIR / f"{cond_name}_ensemble.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "gene", "control_expr", "baseline_expr",
            "pred_expr_mean", "pred_lfc_mean", "residual_delta_mean",
            "up_votes", "down_votes", "n_reps",
        ])
        for idx, g in enumerate(genes):
            w.writerow([
                g,
                f"{ctrl_expr[idx]:.6f}",
                f"{baseline[idx]:.6f}",
                f"{mean_pred[idx]:.6f}",
                f"{mean_lfc[idx]:.6f}",
                f"{mean_res[idx]:.6f}",
                up_counts.get(g, 0),
                down_counts.get(g, 0),
                len(seeds),
            ])

    summary = {
        "condition": cond_name,
        "dataset": dataset,
        "concentration": concentration,
        "smiles": MELPHALAN_SMILES,
        "n_genes": len(genes),
        "seeds": seeds,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "mean_pairwise_residual_r": float(np.mean(pair_r)) if pair_r else None,
        "replicates": rep_meta,
    }
    with open(PREDDIR / f"{cond_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {tsv_path.name} (rep_r={summary['mean_pairwise_residual_r']})", flush=True)


def main() -> int:
    print("Loading CellGemma on GPU (Zub et al., 2015 Melphalan)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cg.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        cg.MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False
    ).eval()
    print(f"Loaded on {model.device}.", flush=True)

    tahoe_dec, tahoe_md = cg.load_decoder("tahoe")
    l1000_dec, l1000_md = cg.load_decoder("l1000")

    g_t_s, c_t_s, b_t_s = cg.load_control_cell_from_tsv(
        str(PREPDIR / "rpmi8226_sensitive_baseline.tsv"), tahoe_md
    )
    run_condition(
        model, tokenizer, "sens_melphalan_5uM_tahoe", "tahoe",
        g_t_s, c_t_s, b_t_s, tahoe_dec, "5.0 uM", seeds=[1, 2, 3],
    )
    run_condition(
        model, tokenizer, "sens_melphalan_50uM_tahoe", "tahoe",
        g_t_s, c_t_s, b_t_s, tahoe_dec, "50.0 uM", seeds=[1, 2, 3],
    )

    g_l_s, c_l_s, b_l_s = load_l1000_baseline_from_gt(
        PREPDIR / "zub2015_ground_truth.tsv", "gse_ctrl_sens_log2", l1000_md
    )
    run_condition(
        model, tokenizer, "sens_melphalan_5uM_l1000", "l1000",
        g_l_s, c_l_s, b_l_s, l1000_dec, "5.0 uM", seeds=[1, 2, 3],
    )

    g_t_r, c_t_r, b_t_r = cg.load_control_cell_from_tsv(
        str(PREPDIR / "rpmi8226_lr5_resistant_baseline.tsv"), tahoe_md
    )
    run_condition(
        model, tokenizer, "res_lr5_melphalan_50uM_tahoe", "tahoe",
        g_t_r, c_t_r, b_t_r, tahoe_dec, "50.0 uM", seeds=[1, 2],
    )

    print("ALL ZUB ET AL. (2015) PREDICTIONS COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
