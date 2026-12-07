#!/usr/bin/env python3
"""Hyperparameter, BatchNorm-alignment & cytokine-cocktail sweep for Yang et al. (2026) CVID CD14+ monocytes."""

import csv
import json
import math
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
TUNEDIR = PAPER_DIR / "results" / "predictions_tuned"
TUNEDIR.mkdir(parents=True, exist_ok=True)

CELL_META_CD14 = (
    "Cell type: CD14+ classical monocyte\n"
    "Tissue: peripheral blood (PBMC)"
)


def cytokine_text_rich(genes: List[str], kg: Dict[str, str], include_cell_meta: bool = True) -> str:
    blocks = []
    for g in genes:
        g_up = g.upper()
        sent = kg[g_up].strip()
        if not sent.startswith(g_up):
            sent = f"{g_up}\n{sent}"
        blocks.append(sent)
    txt = "\n\n".join(blocks)
    if include_cell_meta:
        txt = f"{txt}\n\n{CELL_META_CD14}"
    return txt


def load_bn_aligned_parse_baseline(tsv_path: Path, parse_md: Dict[str, float]):
    """Load healthy CD14 baseline and scale nonzero mean to match parse decoder bn0 (1.4302)."""
    genes, ctrl_expr, _ = cg.load_control_cell_from_tsv(str(tsv_path), parse_md)
    pos = ctrl_expr[ctrl_expr > 0]
    scale = 1.4302 / float(pos.mean()) if len(pos) > 0 else 1.0
    ctrl_aligned = (ctrl_expr * scale).astype(np.float32)
    mean_vec = np.array([parse_md[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_aligned + mean_vec)
    print(f"Aligned Parse baseline (scale={scale:.3f}): nonzero mean={ctrl_aligned[ctrl_aligned > 0].mean():.4f}", flush=True)
    return genes, ctrl_aligned, baseline


def generate_batch(model, tokenizer, prompt: str, temperature: float, num_return_sequences: int = 1, max_new_tokens: int = 4096) -> List[str]:
    formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(model.device)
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


def aggregate_and_save(run_name: str, genes: List[str], ctrl_expr: np.ndarray, baseline: np.ndarray, responses: List[str], decoder, meta: dict) -> None:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    n_genes, n_draws = len(genes), len(responses)

    all_lfc = np.zeros((n_draws, n_genes), dtype=np.float64)
    all_res = np.zeros((n_draws, n_genes), dtype=np.float64)
    all_rank = np.zeros((n_draws, n_genes), dtype=np.float64)
    up_votes = np.zeros(n_genes, dtype=np.int32)
    down_votes = np.zeros(n_genes, dtype=np.int32)
    draw_stats = []

    for d_idx, resp in enumerate(responses):
        _, lfc, res, up, down = cg.reconstruct_expression(resp, genes, ctrl_expr, baseline, decoder)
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
                g, f"{ctrl_expr[i]:.6f}", f"{baseline[i]:.6f}",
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


def main() -> int:
    print("Loading CellGemma on GPU (Yang et al., 2026 Tuned Sweep)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cg.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(cg.MODEL_ID, device_map="auto", dtype=torch.bfloat16, use_kernels=False).eval()

    parse_dec, parse_md = cg.load_decoder("parse")
    kg = cg.load_hf_json("kg_sentences.json")
    genes, ctrl_expr, baseline = load_bn_aligned_parse_baseline(PREPDIR / "cd14_healthy_parse_baseline.tsv", parse_md)

    conditions = [
        ("cd14_IFNG", cytokine_text_rich(["IFNG"], kg, include_cell_meta=True)),
        ("cd14_TNF", cytokine_text_rich(["TNF"], kg, include_cell_meta=True)),
        ("cd14_IFNG_TNF", cytokine_text_rich(["IFNG", "TNF"], kg, include_cell_meta=True)),
    ]

    for cname, pert_text in conditions:
        prompt = cg.build_prompt(pert_text, genes, ctrl_expr, baseline)
        for temp, total_m, batch_n in [(0.0, 1, 1), (0.3, 5, 5), (0.7, 10, 5)]:
            t0 = time.time()
            resps = []
            for b in range(total_m // batch_n):
                torch.manual_seed(200 + b * 17)
                resps.extend(generate_batch(model, tokenizer, prompt, temperature=temp, num_return_sequences=batch_n, max_new_tokens=4096))
            run_name = f"p4_{cname}_T{str(temp).replace('.', '')}_M{total_m}"
            aggregate_and_save(run_name, genes, ctrl_expr, baseline, resps, parse_dec, {"cond": cname, "temp": temp, "M": total_m, "elapsed_sec": round(time.time() - t0, 1)})

    triple_prompt = cg.build_prompt(cytokine_text_rich(["IFNG", "IFNA2", "TNF"], kg, include_cell_meta=True), genes, ctrl_expr, baseline)
    for temp, total_m, batch_n in [(0.3, 5, 5), (0.7, 5, 5)]:
        t0 = time.time()
        torch.manual_seed(500 + int(temp * 100))
        resps = generate_batch(model, tokenizer, triple_prompt, temperature=temp, num_return_sequences=batch_n, max_new_tokens=4096)
        aggregate_and_save(f"p4_cd14_TRIPLE_T{str(temp).replace('.', '')}_M{total_m}", genes, ctrl_expr, baseline, resps, parse_dec, {"cond": "cd14_TRIPLE", "temp": temp, "M": total_m, "elapsed_sec": round(time.time() - t0, 1)})

    print("YANG ET AL. (2026) TUNED SWEEP COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
