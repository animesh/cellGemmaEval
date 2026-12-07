#!/usr/bin/env python3
"""Run baseline CellGemma predictions for Iveland et al. (2025) A549 + PMX / MS-275 / Combo / UNG KO."""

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
PREDDIR = PAPER_DIR / "results" / "predictions_baseline"
PREDDIR.mkdir(parents=True, exist_ok=True)

PMX_SMILES = "C1=CC(=CC=C1CCC2=CNC3=C2C(=O)NC(=N3)N)C(=O)N[C@@H](CCC(=O)O)C(=O)O"
MS275_SMILES = "C1=CC=C(C(=C1)N)NC(=O)C2=CC=C(C=C2)CNC(=O)OCC3=CN=CC=C3"


def run_condition(
    model, tokenizer, cond_name: str, pert_text: str,
    genes: List[str], ctrl_expr: np.ndarray, baseline: np.ndarray,
    decoder, seeds: List[int], max_new_tokens: int = 8192, temperature: float = 0.7,
) -> None:
    prompt = cg.build_prompt(pert_text, genes, ctrl_expr, baseline)
    all_pred, all_lfc, all_res = [], [], []
    up_votes: Dict[str, int] = {}
    down_votes: Dict[str, int] = {}
    reps = []
    t0 = time.time()

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ts = time.time()
        resp = cg.generate_response(model, tokenizer, prompt, temperature=temperature, max_new_tokens=max_new_tokens)
        pred_expr, pred_lfc, res_vec, up, down = cg.reconstruct_expression(resp, genes, ctrl_expr, baseline, decoder)
        dt = time.time() - ts
        all_pred.append(pred_expr)
        all_lfc.append(pred_lfc)
        all_res.append(res_vec)
        for g in set(up):
            up_votes[g] = up_votes.get(g, 0) + 1
        for g in set(down):
            down_votes[g] = down_votes.get(g, 0) + 1
        reps.append({"seed": seed, "elapsed_sec": round(dt, 1), "n_up": len(up), "n_down": len(down), "top_up": up[:15], "top_down": down[:15]})
        print(f"  [{cond_name}] seed={seed}: +{len(up)} up, -{len(down)} down ({dt:.1f}s)", flush=True)

    mean_pred = np.mean(all_pred, axis=0)
    mean_lfc = np.mean(all_lfc, axis=0)
    mean_res = np.mean(all_res, axis=0)

    pair_r = [
        float(np.corrcoef(all_res[i], all_res[j])[0, 1])
        for i in range(len(all_res)) for j in range(i + 1, len(all_res))
        if np.isfinite(np.corrcoef(all_res[i], all_res[j])[0, 1])
    ]

    tsv_path = PREDDIR / f"{cond_name}_ensemble.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["gene", "control_expr", "baseline_expr", "pred_expr_mean", "pred_lfc_mean", "residual_delta_mean", "up_votes", "down_votes", "n_reps"])
        for i, g in enumerate(genes):
            w.writerow([g, f"{ctrl_expr[i]:.6f}", f"{baseline[i]:.6f}", f"{mean_pred[i]:.6f}", f"{mean_lfc[i]:.6f}", f"{mean_res[i]:.6f}", up_votes.get(g, 0), down_votes.get(g, 0), len(seeds)])

    summary = {
        "condition": cond_name,
        "perturbation_text": pert_text[:300],
        "seeds": seeds,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "mean_pairwise_residual_r": float(np.mean(pair_r)) if pair_r else None,
        "replicates": reps,
    }
    with open(PREDDIR / f"{cond_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {tsv_path.name} (rep_r={summary['mean_pairwise_residual_r']})", flush=True)


def main() -> int:
    print("Loading CellGemma on GPU (Iveland et al., 2025 Baseline)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cg.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(cg.MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False).eval()

    tahoe_dec, tahoe_md = cg.load_decoder("tahoe")
    kg = cg.load_hf_json("kg_sentences.json")
    genes, ctrl_expr, baseline = cg.load_control_cell_from_tsv(str(PREPDIR / "a549_tahoe_dmso_baseline.tsv"), tahoe_md)

    pmx_txt = cg.format_drug_perturbation("Pemetrexed", PMX_SMILES, "0.5 uM")
    ms275_txt = cg.format_drug_perturbation("Entinostat", MS275_SMILES, "5.0 uM")
    combo_txt = f"{pmx_txt}\n{ms275_txt}"
    ung_txt = cg.format_knockdown_perturbation(["UNG"], kg)

    run_condition(model, tokenizer, "a549_pmx_0.5uM", pmx_txt, genes, ctrl_expr, baseline, tahoe_dec, [1, 2])
    run_condition(model, tokenizer, "a549_ms275_5uM", ms275_txt, genes, ctrl_expr, baseline, tahoe_dec, [1, 2])
    run_condition(model, tokenizer, "a549_pmx_ms275_combo", combo_txt, genes, ctrl_expr, baseline, tahoe_dec, [1, 2])
    run_condition(model, tokenizer, "a549_ung_ko", ung_txt, genes, ctrl_expr, baseline, tahoe_dec, [1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
