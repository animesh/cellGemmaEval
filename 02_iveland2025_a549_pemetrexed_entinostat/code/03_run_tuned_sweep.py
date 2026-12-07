#!/usr/bin/env python3
"""Hyperparameter & prompt-conditioning sweep for Iveland et al. (2025) A549 + Pemetrexed / Entinostat."""

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CODE_DIR = Path(__file__).resolve().parent
PAPER_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
import cellgemmaRun as cg

PREPDIR = PAPER_DIR / "data" / "prepared"
TUNEDIR = PAPER_DIR / "results" / "predictions_tuned"
TUNEDIR.mkdir(parents=True, exist_ok=True)

PMX_SMILES = "C1=CC(=CC=C1CCC2=CNC3=C2C(=O)NC(=N3)N)C(=O)N[C@@H](CCC(=O)O)C(=O)O"
MS275_SMILES = "C1=CC=C(C(=C1)N)NC(=O)C2=CC=C(C=C2)CNC(=O)OCC3=CN=CC=C3"

CELL_META = (
    "Cell name: CVCL_0023\n"
    "Cell line description: A549 (CVCL_0023): A human lung adenocarcinoma epithelial cell line "
    "with wild-type TP53, KRAS p.G12S, STK11, and SMARCA4 mutations."
)

PMX_RICH = (
    "Drug name: Pemetrexed\n"
    f"Drug SMILES: {PMX_SMILES}\n"
    "Concentration: 0.5 uM\n"
    "Drug description: Pemetrexed is a multitargeted antifolate antimetabolite that inhibits "
    "thymidylate synthase (TYMS), dihydrofolate reductase (DHFR), and glycinamide ribonucleotide "
    "formyltransferase (GART), disrupting purine and pyrimidine nucleotide synthesis and DNA replication.\n"
    f"{CELL_META}"
)

MS275_RICH = (
    "Drug name: Entinostat\n"
    f"Drug SMILES: {MS275_SMILES}\n"
    "Concentration: 5.0 uM\n"
    "Drug description: Entinostat (MS-275) is a benzamide class I selective histone deacetylase "
    "(HDAC1 and HDAC3) inhibitor that induces histone hyperacetylation, p21/CDKN1A cell-cycle arrest, "
    "DNA damage response, and transcriptional reprogramming.\n"
    f"{CELL_META}"
)

COMBO_RICH = (
    "Drug name: Pemetrexed\n"
    f"Drug SMILES: {PMX_SMILES}\n"
    "Concentration: 0.5 uM\n"
    "Drug description: Pemetrexed is a multitargeted antifolate inhibiting TYMS, DHFR, and GART.\n"
    "Drug name: Entinostat\n"
    f"Drug SMILES: {MS275_SMILES}\n"
    "Concentration: 5.0 uM\n"
    "Drug description: Entinostat (MS-275) is a selective class I HDAC1/HDAC3 inhibitor.\n"
    f"{CELL_META}"
)


def generate_batch(model, tokenizer, prompts: List[str], temperature: float, num_return_sequences: int = 1, max_new_tokens: int = 4096) -> List[str]:
    formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
    tokenizer.padding_side = "left"
    inputs = tokenizer(formatted, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [tokenizer.eos_token_id]
    if eot_id is not None and eot_id != tokenizer.unk_token_id:
        eos_ids.append(eot_id)

    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids)
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, num_return_sequences=num_return_sequences)
    else:
        gen_kwargs.update(do_sample=False, num_return_sequences=1)

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    return [tokenizer.decode(outputs[i, prompt_len:], skip_special_tokens=True).strip() for i in range(outputs.shape[0])]


def aggregate_and_save(run_name: str, genes: List[str], ctrl_list: List[np.ndarray], base_list: List[np.ndarray], responses: List[str], decoder, meta: dict) -> None:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    n_genes, n_draws = len(genes), len(responses)

    all_lfc = np.zeros((n_draws, n_genes), dtype=np.float64)
    all_res = np.zeros((n_draws, n_genes), dtype=np.float64)
    all_rank = np.zeros((n_draws, n_genes), dtype=np.float64)
    up_votes = np.zeros(n_genes, dtype=np.int32)
    down_votes = np.zeros(n_genes, dtype=np.int32)
    draw_stats = []

    for d_idx, resp in enumerate(responses):
        _, lfc, res, up, down = cg.reconstruct_expression(resp, genes, ctrl_list[d_idx], base_list[d_idx], decoder)
        all_lfc[d_idx] = lfc
        all_res[d_idx] = res
        seen_up = set()
        for rank, g in enumerate(up):
            if g in seen_up:
                continue
            seen_up.add(g)
            gi = gene_to_idx[g]
            all_rank[d_idx, gi] += 1.0 / math.log2(rank + 2.0)
            up_votes[gi] += 1
        seen_dn = set()
        for rank, g in enumerate(down):
            if g in seen_dn:
                continue
            seen_dn.add(g)
            gi = gene_to_idx[g]
            all_rank[d_idx, gi] -= 1.0 / math.log2(rank + 2.0)
            down_votes[gi] += 1
        draw_stats.append({"draw": d_idx + 1, "n_up": len(up), "n_down": len(down), "top_up": up[:10], "top_down": down[:10]})

    mean_ctrl, mean_base = np.mean(ctrl_list, axis=0), np.mean(base_list, axis=0)
    mean_lfc, std_lfc = all_lfc.mean(axis=0), all_lfc.std(axis=0)
    mean_res, std_res = all_res.mean(axis=0), all_res.std(axis=0)
    mean_rank = all_rank.mean(axis=0)

    t_stat = mean_res / np.maximum(std_res / math.sqrt(max(1, n_draws)), 1e-3)
    t_std = float(np.std(t_stat))
    z_score = (t_stat - float(np.mean(t_stat))) / (t_std if t_std > 0 else 1.0)

    pair_r = [
        float(np.corrcoef(all_res[i], all_res[j])[0, 1])
        for i in range(n_draws) for j in range(i + 1, n_draws)
        if np.std(all_res[i]) > 0 and np.std(all_res[j]) > 0
    ]

    tsv_path = TUNEDIR / f"{run_name}.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "gene", "control_expr", "baseline_expr",
            "pred_lfc_mean", "pred_lfc_std",
            "residual_delta_mean", "residual_delta_std",
            "res_zscore", "stage1_rank_score",
            "up_votes", "down_votes", "n_reps",
        ])
        for i, g in enumerate(genes):
            w.writerow([
                g, f"{mean_ctrl[i]:.6f}", f"{mean_base[i]:.6f}",
                f"{mean_lfc[i]:.6f}", f"{std_lfc[i]:.6f}",
                f"{mean_res[i]:.6f}", f"{std_res[i]:.6f}",
                f"{z_score[i]:.4f}", f"{mean_rank[i]:.6f}",
                int(up_votes[i]), int(down_votes[i]), n_draws,
            ])

    meta_out = dict(meta)
    meta_out.update({"run_name": run_name, "n_draws": n_draws, "mean_pairwise_residual_r": float(np.mean(pair_r)) if pair_r else None, "draws": draw_stats})
    with open(TUNEDIR / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    print(f"Saved {tsv_path.name} (n_draws={n_draws}, rep_r={meta_out['mean_pairwise_residual_r']})", flush=True)


def load_individual_a549_cells(tahoe_md: Dict[str, float], n_cells: int = 10) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    genes = sorted(tahoe_md.keys())
    g2i = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([tahoe_md[g] for g in genes], dtype=np.float32)

    data = json.load(open(PREPDIR / "a549_10cells_tahoe.json", encoding="utf-8"))
    ctrls, bases = [], []
    for cell_dict in data["cells"][:n_cells]:
        vec = np.zeros(len(genes), dtype=np.float32)
        for g, v in cell_dict.items():
            if g in g2i:
                vec[g2i[g]] = float(v)
        ctrls.append(vec)
        bases.append(np.maximum(0.0, vec + mean_vec))
    return genes, ctrls, bases


def main() -> int:
    print("Loading CellGemma on GPU (Iveland et al., 2025 Tuned Sweep)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cg.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(cg.MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False).eval()

    tahoe_dec, tahoe_md = cg.load_decoder("tahoe")
    genes, ctrl_expr, baseline = cg.load_control_cell_from_tsv(str(PREPDIR / "a549_tahoe_dmso_baseline.tsv"), tahoe_md)

    for cname, pert_text in [("pmx_rich", PMX_RICH), ("ms275_rich", MS275_RICH), ("combo_rich", COMBO_RICH)]:
        prompt = cg.build_prompt(pert_text, genes, ctrl_expr, baseline)
        for temp, total_m, batch_n in [(0.0, 1, 1), (0.3, 5, 5), (0.7, 10, 5)]:
            t0 = time.time()
            resps = []
            for b in range(total_m // batch_n):
                torch.manual_seed(100 + b * 17)
                resps.extend(generate_batch(model, tokenizer, [prompt], temperature=temp, num_return_sequences=batch_n, max_new_tokens=4096))
            run_name = f"p1_{cname}_T{str(temp).replace('.', '')}_M{total_m}"
            aggregate_and_save(run_name, genes, [ctrl_expr] * len(resps), [baseline] * len(resps), resps, tahoe_dec, {"cond": cname, "temp": temp, "M": total_m, "elapsed_sec": round(time.time() - t0, 1)})

    mc_genes, mc_ctrls, mc_bases = load_individual_a549_cells(tahoe_md, n_cells=10)
    for cname, pert_text in [("pmx_rich", PMX_RICH), ("ms275_rich", MS275_RICH)]:
        t0 = time.time()
        prompts = [cg.build_prompt(pert_text, mc_genes, c, b) for c, b in zip(mc_ctrls, mc_bases)]
        resps = []
        for start in (0, 5):
            torch.manual_seed(300 + start)
            resps.extend(generate_batch(model, tokenizer, prompts[start : start + 5], temperature=0.3, num_return_sequences=1, max_new_tokens=4096))
        aggregate_and_save(f"p1_{cname}_multicell10_T03", mc_genes, mc_ctrls, mc_bases, resps, tahoe_dec, {"cond": cname, "temp": 0.3, "M": 10, "mode": "multicell10", "elapsed_sec": round(time.time() - t0, 1)})

    print("IVELAND ET AL. (2025) TUNED SWEEP COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
