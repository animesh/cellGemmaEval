#!/usr/bin/env python3
"""Prepare Zub et al. (2015) PLoS ONE (GSE60970 + S1 SILAC + S2 Illumina) data for CellGemma replication."""

import csv
import glob
import gzip
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
DATADIR = PAPER_DIR / "data" / "raw"
OUTDIR = PAPER_DIR / "data" / "prepared"
OUTDIR.mkdir(parents=True, exist_ok=True)

HF_HOME = os.environ.get("HF_HOME", "/cluster/projects/nn9036k/.cache/huggingface")


def find_hf_snapshot() -> Path:
    snaps = sorted(glob.glob(f"{HF_HOME}/hub/models--google--cellgemma-e4b/snapshots/*"))
    if not snaps:
        raise FileNotFoundError(
            f"Could not find google/cellgemma-e4b snapshot under HF_HOME={HF_HOME}"
        )
    return Path(snaps[-1])


def check_gse_protocol() -> None:
    print("=== GSE60970 protocol/description lines ===")
    with gzip.open(DATADIR / "GSE60970_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if any(k in line.lower() for k in ("treat", "melph", "protocol", "descrip", "dose", "um", "µm")):
                print(" ", line.strip()[:220])


def load_gpl6947() -> Dict[str, str]:
    probe_to_gene: Dict[str, str] = {}
    with gzip.open(DATADIR / "GPL6947.annot.gz", "rt", encoding="utf-8", errors="replace") as f:
        in_tbl = False
        id_idx = sym_idx = -1
        for line in f:
            line = line.rstrip("\r\n")
            if line == "!platform_table_begin":
                in_tbl = True
                hdr = next(f).rstrip("\r\n").split("\t")
                id_idx = hdr.index("ID")
                sym_idx = hdr.index("Gene symbol")
                continue
            if line == "!platform_table_end":
                break
            if in_tbl:
                parts = line.split("\t")
                if len(parts) > sym_idx:
                    pid = parts[id_idx].strip()
                    sym = parts[sym_idx].strip()
                    if sym and sym != "---":
                        sym = sym.split("///")[0].strip().upper()
                        if sym:
                            probe_to_gene[pid] = sym
    print(f"GPL6947 mapped probes: {len(probe_to_gene)} ({len(set(probe_to_gene.values()))} unique genes)")
    return probe_to_gene


def load_gse60970(probe_to_gene: Dict[str, str]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    titles: List[str] = []
    probe_ids: List[str] = []
    mat_rows: List[List[float]] = []

    with gzip.open(DATADIR / "GSE60970_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        in_tbl = False
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.split("\t")[1:]]
            elif line == "!series_matrix_table_begin":
                in_tbl = True
                _hdr = next(f)
                continue
            elif line == "!series_matrix_table_end":
                break
            elif in_tbl:
                parts = line.split("\t")
                pid = parts[0].strip('"')
                if pid not in probe_to_gene:
                    continue
                vals = []
                ok = True
                for x in parts[1:]:
                    try:
                        vals.append(float(x))
                    except ValueError:
                        ok = False
                        break
                if ok and len(vals) == len(titles):
                    probe_ids.append(pid)
                    mat_rows.append(vals)

    mat = np.array(mat_rows, dtype=np.float64)
    print(f"GSE60970 mapped expression matrix: {mat.shape}, min={mat.min():.3f}, max={mat.max():.3f}")

    groups = {
        "ctrl_sens": [i for i, t in enumerate(titles) if "LR5" not in t and "control" in t],
        "treat_sens": [i for i, t in enumerate(titles) if "LR5" not in t and "treated" in t],
        "ctrl_res": [i for i, t in enumerate(titles) if "LR5" in t and "control" in t],
        "treat_res": [i for i, t in enumerate(titles) if "LR5" in t and "treated" in t],
    }
    for k, idxs in groups.items():
        print(f"  group {k} (n={len(idxs)}): {[titles[i] for i in idxs]}")

    gene_best: Dict[str, Tuple[float, np.ndarray]] = {}
    for row_idx, pid in enumerate(probe_ids):
        gene = probe_to_gene[pid]
        row = mat[row_idx]
        mean_val = float(row.mean())
        if gene not in gene_best or mean_val > gene_best[gene][0]:
            gene_best[gene] = (mean_val, row)

    genes = sorted(gene_best.keys())
    gene_mat = np.vstack([gene_best[g][1] for g in genes])
    print(f"Collapsed to {len(genes)} unique genes.")

    out = {k: gene_mat[:, idxs] for k, idxs in groups.items()}
    return genes, out


def parse_s2_table() -> Dict[str, dict]:
    """Parse PLOS ONE S2_Table.csv (Illumina DEGs LR5 vs RPMI8226)."""
    s2: Dict[str, dict] = {}
    with open(DATADIR / "S2_Table.csv", encoding="latin1", errors="replace") as f:
        reader = csv.reader(f)
        _hdr = next(reader)
        for row in reader:
            if len(row) < 12:
                continue
            gene = (row[0] or row[1]).strip().upper()
            if not gene or gene == "NA":
                continue
            try:
                lrc_c_log2fc = float(row[8])
                lrc_c_p = float(row[11]) if row[11] else 1.0
                lrt_t_log2fc = float(row[4]) if row[4] else float("nan")
            except ValueError:
                continue
            if gene not in s2 or abs(lrc_c_log2fc) > abs(s2[gene]["lrc_c_log2fc"]):
                s2[gene] = {
                    "lrc_c_log2fc": lrc_c_log2fc,
                    "lrc_c_p": lrc_c_p,
                    "lrt_t_log2fc": lrt_t_log2fc,
                }
    print(f"S2_Table parsed: {len(s2)} unique genes")
    return s2


def parse_s1_silac() -> Dict[str, dict]:
    """Parse PLOS ONE S1_Table.txt (MaxQuant SILAC LR5/H vs RPMI8226/L)."""
    s1: Dict[str, dict] = {}
    with open(DATADIR / "S1_Table.txt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("Reverse", "").strip() == "+" or row.get("Contaminant", "").strip() == "+":
                continue
            try:
                pep = float(row.get("PEP", "1") or "1")
                ratio_norm = float(row.get("Ratio H/L Normalized", "") or "nan")
            except ValueError:
                continue
            if not math.isfinite(ratio_norm) or ratio_norm <= 0 or pep >= 0.01:
                continue
            log2_ratio = math.log2(ratio_norm)
            raw_genes = row.get("Gene Names", "").strip()
            if not raw_genes:
                continue
            primary = raw_genes.split(";")[0].strip().upper()
            all_syms = [g.strip().upper() for g in raw_genes.split(";") if g.strip()]
            targets = [primary]
            for g in all_syms:
                if g.startswith("AKR1C") and g not in targets:
                    targets.append(g)
            for g in targets:
                if g not in s1 or pep < s1[g]["pep"]:
                    s1[g] = {
                        "ratio_hl_norm": ratio_norm,
                        "log2_ratio_hl_norm": log2_ratio,
                        "pep": pep,
                        "all_gene_names": raw_genes,
                    }
    print(f"S1_Table SILAC parsed (PEP<0.01, quantified): {len(s1)} genes")
    return s1


def write_cellgemma_baseline(
    genes: List[str],
    log2_expr: np.ndarray,
    out_path: Path,
    target_sum_expm1: float,
) -> None:
    """Convert quantile-normalized log2 microarray intensity to CellGemma log1p normalized scale."""
    floor = float(np.percentile(log2_expr, 10))
    linear = np.maximum(0.0, np.power(2.0, log2_expr) - math.pow(2.0, floor))
    total = float(linear.sum())
    if total > 0:
        linear = linear * (target_sum_expm1 / total)
    log1p_expr = np.log1p(linear)

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["gene", "log1p_expr"])
        for g, v in zip(genes, log1p_expr):
            w.writerow([g, f"{v:.6f}"])

    order = np.argsort(log1p_expr)[::-1]
    top20 = [genes[i] for i in order[:20]]
    print(
        f"Wrote baseline {out_path.name}: nonzero={(log1p_expr > 0).sum()}/{len(genes)}, "
        f"max={log1p_expr.max():.3f}, p95={np.percentile(log1p_expr, 95):.3f}"
    )
    print(f"  Top 20 expressed genes: {' '.join(top20)}")


def main() -> None:
    check_gse_protocol()
    probe_to_gene = load_gpl6947()
    genes, grp = load_gse60970(probe_to_gene)
    s2 = parse_s2_table()
    s1 = parse_s1_silac()

    snap = find_hf_snapshot()
    cs = json.load(open(snap / "controls_sample.json", encoding="utf-8"))
    tahoe_sums = [
        float(np.expm1(np.array(c["expression"], dtype=np.float64)).sum())
        for c in cs["tahoe"]["cells"]
    ]
    target_sum = float(np.median(tahoe_sums))
    print(f"Tahoe median sum(expm1(expr)) across 100 cells: {target_sum:.1f}")

    mean_ctrl_sens = grp["ctrl_sens"].mean(axis=1)
    mean_treat_sens = grp["treat_sens"].mean(axis=1)
    mean_ctrl_res = grp["ctrl_res"].mean(axis=1)
    mean_treat_res = grp["treat_res"].mean(axis=1)

    write_cellgemma_baseline(genes, mean_ctrl_sens, OUTDIR / "rpmi8226_sensitive_baseline.tsv", target_sum)
    write_cellgemma_baseline(genes, mean_ctrl_res, OUTDIR / "rpmi8226_lr5_resistant_baseline.tsv", target_sum)

    gt_path = OUTDIR / "zub2015_ground_truth.tsv"
    acute_sens_fc = mean_treat_sens - mean_ctrl_sens
    acute_res_fc = mean_treat_res - mean_ctrl_res
    chronic_fc = mean_ctrl_res - mean_ctrl_sens

    with open(gt_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "gene",
            "gse_ctrl_sens_log2",
            "gse_ctrl_res_log2",
            "gse_acute_sens_log2fc",
            "gse_acute_res_log2fc",
            "gse_chronic_lr5_vs_sens_log2fc",
            "s2_lrc_c_log2fc",
            "s2_lrc_c_p",
            "s1_silac_ratio_hl_norm",
            "s1_silac_log2fc",
            "s1_silac_pep",
        ])
        all_genes = sorted(set(genes) | set(s2.keys()) | set(s1.keys()))
        g_idx = {g: i for i, g in enumerate(genes)}
        for g in all_genes:
            i = g_idx.get(g)
            w.writerow([
                g,
                f"{mean_ctrl_sens[i]:.6f}" if i is not None else "",
                f"{mean_ctrl_res[i]:.6f}" if i is not None else "",
                f"{acute_sens_fc[i]:.6f}" if i is not None else "",
                f"{acute_res_fc[i]:.6f}" if i is not None else "",
                f"{chronic_fc[i]:.6f}" if i is not None else "",
                f"{s2[g]['lrc_c_log2fc']:.6f}" if g in s2 else "",
                f"{s2[g]['lrc_c_p']:.6e}" if g in s2 else "",
                f"{s1[g]['ratio_hl_norm']:.6f}" if g in s1 else "",
                f"{s1[g]['log2_ratio_hl_norm']:.6f}" if g in s1 else "",
                f"{s1[g]['pep']:.6e}" if g in s1 else "",
            ])
    print(f"Saved unified ground truth: {gt_path} ({len(all_genes)} genes)")


if __name__ == "__main__":
    main()
