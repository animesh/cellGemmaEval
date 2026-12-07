#!/usr/bin/env python3
"""Run two-stage perturbation prediction with Google DeepMind's CellGemma (google/cellgemma-e4b).

Implements the official CellGemma inference pipeline:
  Stage 1: Gemma 4 E4B model generates ranked residual differentially expressed genes (+GENE / -GENE).
  Stage 2: Dataset-specific ExpressionDecoder MLP reconstructs continuous expression and log-fold change (LFC).

Examples:
  # Run both official examples (Panobinostat on tahoe + MYC knockdown on k562):
  python cellgemmaRun.py --mode demo --max-new-tokens 512 --out-dir cellgemma_out

  # Single drug perturbation on tahoe:
  python cellgemmaRun.py --mode drug --dataset tahoe \
      --drug-name Panobinostat \
      --smiles "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1" \
      --concentration "0.5 uM" \
      --out-dir cellgemma_out

  # Single or combinatorial CRISPR knockdown on k562 / norman:
  python cellgemmaRun.py --mode knockdown --dataset k562 --gene MYC --out-dir cellgemma_out
  python cellgemmaRun.py --mode knockdown --dataset norman --gene CEBPE --gene KLF1 --out-dir cellgemma_out

  # Cytokine stimulation on parse / dong:
  python cellgemmaRun.py --mode cytokine --dataset parse --gene IFNG --out-dir cellgemma_out

  # Quick check of tokenizer, prompt formatting, and ExpressionDecoder without loading the 18 GB LLM:
  python cellgemmaRun.py --check-setup
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"

SUPPORTED_DECODERS = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)

# Official fixed preamble from google/cellgemma-e4b (must not be reworded).
PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Task one-hot encoding for the `mean_global` residual task.
_MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]


def load_hf_json(filename: str, repo_id: str = MODEL_ID) -> dict:
    """Download and parse a JSON file from the CellGemma Hub repository."""
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage-2 MLP decoder reconstructing expression deltas from rank features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        max_exp_arg: float = 88.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: List[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(
    name: str, repo_id: str = MODEL_ID
) -> Tuple[ExpressionDecoder, Dict[str, float]]:
    """Load a dataset-specific ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json", repo_id=repo_id)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights_path = hf_hub_download(
        repo_id=repo_id, filename=f"decoders/{name}/model.safetensors"
    )
    decoder.load_state_dict(safetensors.torch.load_file(weights_path))
    mean_deltas = load_hf_json(
        f"decoders/{name}/mean_delta_global.json", repo_id=repo_id
    )
    return decoder.eval(), {k.upper(): float(v) for k, v in mean_deltas.items()}


def load_control_cell_from_hub(
    controls_data: dict,
    dataset: str,
    cell_idx: int,
    mean_deltas: Dict[str, float],
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Return (genes, control_expr, mean_shift_baseline) from bundled controls_sample.json."""
    if dataset not in controls_data:
        raise ValueError(
            f"Dataset '{dataset}' not in bundled controls_sample.json "
            f"(available: {sorted(controls_data.keys())}). "
            f"Pass --control-tsv with your own pseudobulked log1p control profile."
        )
    controls = controls_data[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cells = controls["cells"]
    if not (0 <= cell_idx < len(cells)):
        raise IndexError(
            f"cell_idx={cell_idx} out of range for dataset '{dataset}' (0..{len(cells) - 1})"
        )
    ctrl_expr = np.array(cells[cell_idx]["expression"], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def load_control_cell_from_tsv(
    tsv_path: str, mean_deltas: Dict[str, float]
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Load a custom pseudobulked log1p control profile (two columns: gene, expression)."""
    expr_map: Dict[str, float] = {}
    with open(tsv_path, encoding="utf-8") as f:
        sample = f.read(1024)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,")
        reader = csv.reader(f, dialect)
        for row_idx, row in enumerate(reader):
            if len(row) < 2:
                continue
            gene = row[0].strip().upper()
            try:
                val = float(row[1])
            except ValueError:
                if row_idx == 0:
                    continue
                raise
            expr_map[gene] = val

    genes = sorted(mean_deltas.keys())
    ctrl_expr = np.array([expr_map.get(g, 0.0) for g in genes], dtype=np.float32)
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def build_source_sentence(
    expr: np.ndarray, gene_names: List[str], top_k: int = 1000
) -> str:
    """Format an expression vector into a rank-ordered top-K gene sentence."""
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])


def build_prompt(
    perturbation_text: str,
    gene_names: List[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
) -> str:
    """Assemble the fixed CellGemma perturbation prompt template."""
    return (
        f"{PROMPT_INSTRUCTION}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names)}\n"
        "Target: "
    )


def format_drug_perturbation(
    drug_name: str, smiles: str, concentration: str
) -> str:
    """Format small-molecule perturbation metadata."""
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration}"
    )


def format_knockdown_perturbation(
    genes: List[str], kg_sentences: Dict[str, str]
) -> str:
    """Format single or combinatorial CRISPR knockdowns with KG sentences."""
    lines = []
    for g in genes:
        g_up = g.upper()
        if g_up not in kg_sentences:
            raise KeyError(f"Gene '{g_up}' not found in kg_sentences.json")
        lines.append(f"Gene knockdown: {kg_sentences[g_up].strip()}")
    return "\n".join(lines)


def format_cytokine_perturbation(
    genes: List[str], kg_sentences: Dict[str, str]
) -> str:
    """Format single or combinatorial cytokine stimulations with KG sentences."""
    lines = []
    for g in genes:
        g_up = g.upper()
        if g_up not in kg_sentences:
            raise KeyError(f"Cytokine gene '{g_up}' not found in kg_sentences.json")
        lines.append(f"{g_up}: {kg_sentences[g_up].strip()}")
    return "\n".join(lines)


def parse_output_sentence(
    sentence: str, gene_to_idx: Dict[str, int]
) -> Tuple[List[str], List[str]]:
    """Split model output into known upregulated (+) and downregulated (-) genes."""
    tokens = sentence.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct_expression(
    response_text: str,
    gene_names: List[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Reconstruct (predicted_expr, predicted_lfc, residual_vec, up_genes, down_genes)."""
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    up, down = parse_output_sentence(response_text, gene_to_idx)

    residual_vec = np.zeros_like(baseline)
    if up or down:
        features, ctrl_vals, indices = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(g_list):
                idx = gene_to_idx[gene]
                features.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + _MEAN_GLOBAL_TASK_ONE_HOT
                )
                ctrl_vals.append(float(baseline[idx]))
                indices.append(idx)

        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[indices] = deltas.cpu().numpy().flatten()

    predicted_expr = baseline + residual_vec
    predicted_lfc = predicted_expr - ctrl_expr
    return predicted_expr, predicted_lfc, residual_vec, up, down


def generate_response(
    model,
    tokenizer,
    prompt: str,
    temperature: float = 0.7,
    max_new_tokens: int = 8192,
) -> str:
    """Run Stage-1 CellGemma generation with native Gemma 4 turn framing."""
    formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [tokenizer.eos_token_id]
    if eot_id is not None and eot_id != tokenizer.unk_token_id:
        eos_ids.append(eot_id)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )

    gen_tokens = outputs[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:60] or "run"


def save_results(
    out_dir: Path,
    run_name: str,
    dataset: str,
    perturbation_text: str,
    response_text: str,
    genes: List[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    pred_expr: np.ndarray,
    pred_lfc: np.ndarray,
    residual_vec: np.ndarray,
    up_genes: List[str],
    down_genes: List[str],
    top_n_print: int = 15,
) -> None:
    """Write TSV table and JSON summary, and print top shifted genes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = sanitize_slug(run_name)

    up_rank = {g: i + 1 for i, g in enumerate(up_genes)}
    down_rank = {g: i + 1 for i, g in enumerate(down_genes)}

    order = np.argsort(np.abs(pred_lfc))[::-1]
    tsv_path = out_dir / f"{slug}_predictions.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "gene",
                "control_expr",
                "baseline_expr",
                "predicted_expr",
                "predicted_lfc",
                "residual_delta",
                "residual_direction",
                "residual_rank",
            ]
        )
        for idx in order:
            g = genes[idx]
            if g in up_rank:
                direction, rank = "+", str(up_rank[g])
            elif g in down_rank:
                direction, rank = "-", str(down_rank[g])
            else:
                direction, rank = "", ""
            writer.writerow(
                [
                    g,
                    f"{ctrl_expr[idx]:.6f}",
                    f"{baseline[idx]:.6f}",
                    f"{pred_expr[idx]:.6f}",
                    f"{pred_lfc[idx]:.6f}",
                    f"{residual_vec[idx]:.6f}",
                    direction,
                    rank,
                ]
            )

    summary_path = out_dir / f"{slug}_summary.json"
    summary = {
        "run_name": run_name,
        "model_id": MODEL_ID,
        "dataset": dataset,
        "perturbation_text": perturbation_text,
        "n_genes": len(genes),
        "n_residual_up": len(up_genes),
        "n_residual_down": len(down_genes),
        "top_residual_up": up_genes[:top_n_print],
        "top_residual_down": down_genes[:top_n_print],
        "raw_response": response_text,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {run_name} (dataset={dataset}) ===")
    print(f"Predicted residual genes: +{len(up_genes)} up, -{len(down_genes)} down")
    print(f"Top residual +genes: {' '.join(up_genes[:top_n_print]) or '(none)'}")
    print(f"Top residual -genes: {' '.join(down_genes[:top_n_print]) or '(none)'}")
    print(f"Saved TSV    : {tsv_path}")
    print(f"Saved summary: {summary_path}")


def run_check_setup(model_id: str) -> int:
    """Verify transformers/Gemma-4 config, tokenizer, KG/controls, and ExpressionDecoder on CPU."""
    print(f"PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    cfg = AutoConfig.from_pretrained(model_id)
    print(f"Model config OK: model_type={cfg.model_type}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    print(f"Tokenizer OK: vocab_size={len(tokenizer)}, <turn|> id={eot_id}")

    controls_data = load_hf_json("controls_sample.json", repo_id=model_id)
    kg_sentences = load_hf_json("kg_sentences.json", repo_id=model_id)
    print(
        f"Helper files OK: {len(controls_data)} sample datasets, "
        f"{len(kg_sentences)} KG gene sentences"
    )

    decoder, mean_deltas = load_decoder("tahoe", repo_id=model_id)
    genes, ctrl_expr, baseline = load_control_cell_from_hub(
        controls_data, "tahoe", 0, mean_deltas
    )
    prompt = build_prompt(
        format_drug_perturbation(
            "Panobinostat",
            "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            "0.5 uM",
        ),
        genes,
        ctrl_expr,
        baseline,
    )
    tok_count = len(
        tokenizer(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            add_special_tokens=False,
        )["input_ids"]
    )
    sample_resp = f"+{genes[0]} -{genes[1]}"
    pred_expr, pred_lfc, _, up, down = reconstruct_expression(
        sample_resp, genes, ctrl_expr, baseline, decoder
    )
    assert pred_expr.shape == ctrl_expr.shape
    assert np.all(np.isfinite(pred_expr))
    assert float(pred_expr.min()) >= -1e-5, f"Unexpected negative pred_expr: {pred_expr.min()}"
    print(
        f"Prompt & ExpressionDecoder OK: prompt_tokens={tok_count}, "
        f"genes={len(genes)}, min_pred={pred_expr.min():.6f}, "
        f"sample_reconstruct=(+{len(up)}, -{len(down)})"
    )
    print("SETUP CHECK PASSED.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CellGemma (google/cellgemma-e4b) two-stage perturbation prediction."
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help=f"Hugging Face model ID or local path (default: {MODEL_ID}).",
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "drug", "knockdown", "cytokine", "custom"),
        default="demo",
        help="Prediction mode (default: demo).",
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DECODERS,
        default="tahoe",
        help="ExpressionDecoder dataset name (default: tahoe).",
    )
    parser.add_argument(
        "--cell-idx",
        type=int,
        default=0,
        help="Control cell index in bundled controls_sample.json (default: 0).",
    )
    parser.add_argument(
        "--control-tsv",
        default=None,
        help="Optional 2-column TSV/CSV (gene, log1p_expression) overriding bundled control cell.",
    )
    parser.add_argument("--drug-name", default=None, help="Drug name (for --mode drug).")
    parser.add_argument("--smiles", default=None, help="Drug SMILES (for --mode drug).")
    parser.add_argument(
        "--concentration",
        default="1.0 uM",
        help="Drug concentration with units, e.g. '0.5 uM' (for --mode drug).",
    )
    parser.add_argument(
        "--gene",
        action="append",
        dest="genes",
        help="Target gene symbol (repeat for combinatorial knockdown/cytokine).",
    )
    parser.add_argument(
        "--perturbation-text",
        default=None,
        help="Raw perturbation description block (for --mode custom).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8192,
        help="Max generated tokens (8192 matches benchmarks; use 256-512 for quick tests).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (official default: 0.7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        default="cellgemma_out",
        help="Output directory for TSV predictions and JSON summaries.",
    )
    parser.add_argument(
        "--check-setup",
        action="store_true",
        help="Verify environment, tokenizer, and ExpressionDecoder on CPU without loading the 18 GB LLM.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.check_setup:
        return run_check_setup(args.model_id)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not torch.cuda.is_available():
        print(
            "Warning: CUDA GPU not detected; running CellGemma on CPU will be very slow.",
            file=sys.stderr,
        )

    print(f"Loading tokenizer & model: {args.model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",
        dtype=dtype,
        use_kernels=False,
    ).eval()
    print(f"Loaded {args.model_id} on {model.device} ({dtype}).", flush=True)

    controls_data = load_hf_json("controls_sample.json", repo_id=args.model_id)
    kg_sentences = load_hf_json("kg_sentences.json", repo_id=args.model_id)
    out_dir = Path(args.out_dir)

    jobs: List[Tuple[str, str, str, int, Optional[str]]] = []
    # Each job: (run_name, dataset, perturbation_text, cell_idx, control_tsv)
    if args.mode == "demo":
        jobs.append(
            (
                "demo_tahoe_panobinostat",
                "tahoe",
                format_drug_perturbation(
                    "Panobinostat",
                    "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
                    "0.5 uM",
                ),
                0,
                None,
            )
        )
        jobs.append(
            (
                "demo_k562_MYC_knockdown",
                "k562",
                format_knockdown_perturbation(["MYC"], kg_sentences),
                0,
                None,
            )
        )
    elif args.mode == "drug":
        if not args.drug_name or not args.smiles:
            print("Error: --mode drug requires --drug-name and --smiles.", file=sys.stderr)
            return 2
        jobs.append(
            (
                f"{args.dataset}_{args.drug_name}",
                args.dataset,
                format_drug_perturbation(args.drug_name, args.smiles, args.concentration),
                args.cell_idx,
                args.control_tsv,
            )
        )
    elif args.mode == "knockdown":
        if not args.genes:
            print("Error: --mode knockdown requires at least one --gene.", file=sys.stderr)
            return 2
        jobs.append(
            (
                f"{args.dataset}_ko_{'_'.join(g.upper() for g in args.genes)}",
                args.dataset,
                format_knockdown_perturbation(args.genes, kg_sentences),
                args.cell_idx,
                args.control_tsv,
            )
        )
    elif args.mode == "cytokine":
        if not args.genes:
            print("Error: --mode cytokine requires at least one --gene.", file=sys.stderr)
            return 2
        jobs.append(
            (
                f"{args.dataset}_cytokine_{'_'.join(g.upper() for g in args.genes)}",
                args.dataset,
                format_cytokine_perturbation(args.genes, kg_sentences),
                args.cell_idx,
                args.control_tsv,
            )
        )
    elif args.mode == "custom":
        if not args.perturbation_text:
            print("Error: --mode custom requires --perturbation-text.", file=sys.stderr)
            return 2
        jobs.append(
            (
                f"{args.dataset}_custom",
                args.dataset,
                args.perturbation_text,
                args.cell_idx,
                args.control_tsv,
            )
        )

    for run_name, dataset, pert_text, cell_idx, ctrl_tsv in jobs:
        print(f"\nRunning {run_name} (dataset={dataset}) ...", flush=True)
        decoder, mean_deltas = load_decoder(dataset, repo_id=args.model_id)
        if ctrl_tsv:
            genes, ctrl_expr, baseline = load_control_cell_from_tsv(
                ctrl_tsv, mean_deltas
            )
        else:
            genes, ctrl_expr, baseline = load_control_cell_from_hub(
                controls_data, dataset, cell_idx, mean_deltas
            )

        prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
        response_text = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        pred_expr, pred_lfc, residual_vec, up_genes, down_genes = (
            reconstruct_expression(
                response_text=response_text,
                gene_names=genes,
                ctrl_expr=ctrl_expr,
                baseline=baseline,
                decoder=decoder,
            )
        )
        save_results(
            out_dir=out_dir,
            run_name=run_name,
            dataset=dataset,
            perturbation_text=pert_text,
            response_text=response_text,
            genes=genes,
            ctrl_expr=ctrl_expr,
            baseline=baseline,
            pred_expr=pred_expr,
            pred_lfc=pred_lfc,
            residual_vec=residual_vec,
            up_genes=up_genes,
            down_genes=down_genes,
        )

    print("\nAll CellGemma predictions completed.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
