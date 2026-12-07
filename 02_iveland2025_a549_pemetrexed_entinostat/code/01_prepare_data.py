#!/usr/bin/env python3
"""Prepare baselines (Tahoe-100M A549 DMSO pseudobulk + 10 single cells) and LFQ proteome GT for Iveland et al. (2025)."""

import csv
import glob
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq

PAPER_DIR = Path(__file__).resolve().parent.parent
RAWDIR = PAPER_DIR / "data" / "raw"
PREPDIR = PAPER_DIR / "data" / "prepared"
PREPDIR.mkdir(parents=True, exist_ok=True)

HF_HOME = os.environ.get("HF_HOME", "/cluster/projects/nn9036k/.cache/huggingface")


def find_hf_snapshot() -> Path:
    snaps = sorted(glob.glob(f"{HF_HOME}/hub/models--google--cellgemma-e4b/snapshots/*"))
    if not snaps:
        raise FileNotFoundError(f"Could not find google/cellgemma-e4b snapshot under HF_HOME={HF_HOME}")
    return Path(snaps[-1])


def col_to_idx(ref: str) -> int:
    letters = re.match(r"([A-Z]+)", ref).group(1)
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheets(path: Path) -> Dict[str, List[List[str]]]:
    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    with zipfile.ZipFile(path) as z:
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                sst.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"].lstrip("/") for rel in rels}
        out = {}
        for sh in wb.findall(".//m:sheet", ns):
            name = sh.attrib["name"]
            target = rid_to_target[
                sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            ]
            if not target.startswith("xl/"):
                target = "xl/" + target
            sroot = ET.fromstring(z.read(target))
            rows = []
            for row in sroot.findall(".//m:sheetData/m:row", ns):
                cells = {}
                max_c = 0
                for c in row.findall("m:c", ns):
                    ci = col_to_idx(c.attrib["r"])
                    max_c = max(max_c, ci)
                    t = c.attrib.get("t", "")
                    v = c.find("m:v", ns)
                    if t == "s" and v is not None:
                        val = sst[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(
                            x.text or ""
                            for x in c.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                        )
                    elif v is not None:
                        val = v.text
                    else:
                        val = ""
                    cells[ci] = val
                rows.append([cells.get(i, "") for i in range(max_c + 1)])
            out[name] = rows
        return out


def main() -> None:
    print("=== Preparing Iveland et al. (2025) A549 Pemetrexed / Entinostat ===")
    snap = find_hf_snapshot()
    tahoe_md = json.load(open(snap / "decoders/tahoe/mean_delta_global.json", encoding="utf-8"))
    tahoe_genes = set(g.upper() for g in tahoe_md.keys())

    # 1. Build Tahoe-100M A549 (CVCL_0023) DMSO pseudobulk baseline (Table M.4 depth = 1,543)
    gm = pq.read_table(RAWDIR / "gene_metadata.parquet").to_pydict()
    tok_to_sym = {int(tid): str(sym).upper() for tid, sym in zip(gm["token_id"], gm["gene_symbol"]) if sym}

    tbl = pq.read_table(RAWDIR / "tahoe_a549_dmso_cells.parquet")
    genes_list = tbl["genes"].to_pylist()
    exprs_list = tbl["expressions"].to_pylist()

    target_depth = 1543.0
    counts: Dict[str, float] = {}
    indiv_cells = []
    for g_ids, vals in zip(genes_list, exprs_list):
        cdict: Dict[str, float] = {}
        for gid, val in zip(g_ids, vals):
            if val <= 0:
                continue
            sym = tok_to_sym.get(int(gid))
            if sym and sym in tahoe_genes:
                v = float(val)
                counts[sym] = counts.get(sym, 0.0) + v
                cdict[sym] = cdict.get(sym, 0.0) + v
        tot_c = sum(cdict.values())
        if tot_c > 0 and len(indiv_cells) < 10:
            indiv_cells.append({g: round(math.log1p(v * (target_depth / tot_c)), 6) for g, v in cdict.items()})

    total = sum(counts.values())
    baseline_path = PREPDIR / "a549_tahoe_dmso_baseline.tsv"
    expr_vec = []
    with open(baseline_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["gene", "log1p_expr"])
        for g in sorted(tahoe_genes):
            norm_val = math.log1p(counts.get(g, 0.0) * (target_depth / total)) if total > 0 else 0.0
            expr_vec.append((g, norm_val))
            w.writerow([g, f"{norm_val:.6f}"])

    with open(PREPDIR / "a549_10cells_tahoe.json", "w", encoding="utf-8") as f:
        json.dump({"target_depth": target_depth, "n_cells": len(indiv_cells), "cells": indiv_cells}, f)

    vals_arr = np.array([v for _, v in expr_vec])
    print(f"  A549 Tahoe DMSO pseudobulk (n={len(genes_list)} cells): nonzero={(vals_arr > 0).sum()}/{len(vals_arr)}")
    print(f"  Exported {len(indiv_cells)} individual A549 cells -> a549_10cells_tahoe.json")

    # 2. Parse MOESM6.xlsx LFQ Proteomics ground truth
    sheets = read_xlsx_sheets(RAWDIR / "MOESM6.xlsx")
    rows = next(iter(sheets.values()))
    idx_gene = 2
    idx_med_ctr, idx_med_pmx, idx_med_combo, idx_med_ms = 4, 5, 6, 7
    idx_fc_pmx, idx_fc_combo, idx_fc_ms = 8, 9, 10
    idx_p_pmx, idx_p_combo, idx_p_ms = 12, 13, 14
    idx_q_pmx, idx_q_combo, idx_q_ms = 16, 17, 18

    def parse_num(s, sentinel=-99.0):
        try:
            v = float(s)
            if not math.isfinite(v) or v <= sentinel:
                return None
            return v
        except Exception:
            return None

    gt: Dict[str, dict] = {}
    for r in rows[2:]:
        if len(r) <= idx_fc_ms:
            continue
        raw_g = r[idx_gene].strip()
        if not raw_g:
            continue
        primary = raw_g.split(";")[0].strip().upper()
        if not primary:
            continue
        med_ctr = parse_num(r[idx_med_ctr])
        if med_ctr is None:
            continue
        fc_pmx = None if parse_num(r[idx_med_pmx]) is None else parse_num(r[idx_fc_pmx])
        fc_combo = None if parse_num(r[idx_med_combo]) is None else parse_num(r[idx_fc_combo])
        fc_ms = None if parse_num(r[idx_med_ms]) is None else parse_num(r[idx_fc_ms])
        if fc_pmx is None and fc_combo is None and fc_ms is None:
            continue
        entry = {
            "med_ctr": med_ctr,
            "log2fc_pmx": fc_pmx,
            "log2fc_combo": fc_combo,
            "log2fc_ms275": fc_ms,
            "p_pmx": parse_num(r[idx_p_pmx], sentinel=-1.0),
            "p_combo": parse_num(r[idx_p_combo], sentinel=-1.0),
            "p_ms275": parse_num(r[idx_p_ms], sentinel=-1.0),
            "q_pmx": parse_num(r[idx_q_pmx], sentinel=-1.0) if len(r) > idx_q_pmx else None,
            "q_combo": parse_num(r[idx_q_combo], sentinel=-1.0) if len(r) > idx_q_combo else None,
            "q_ms275": parse_num(r[idx_q_ms], sentinel=-1.0) if len(r) > idx_q_ms else None,
        }
        if primary not in gt or med_ctr > gt[primary]["med_ctr"]:
            gt[primary] = entry

    gt_path = PREPDIR / "paper1_proteome_gt.tsv"
    with open(gt_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow([
            "gene", "med_ctr", "log2fc_pmx", "log2fc_combo", "log2fc_ms275",
            "p_pmx", "p_combo", "p_ms275", "q_pmx", "q_combo", "q_ms275",
        ])
        for g in sorted(gt):
            d = gt[g]
            w.writerow([
                g,
                f"{d['med_ctr']:.6f}",
                "" if d["log2fc_pmx"] is None else f"{d['log2fc_pmx']:.6f}",
                "" if d["log2fc_combo"] is None else f"{d['log2fc_combo']:.6f}",
                "" if d["log2fc_ms275"] is None else f"{d['log2fc_ms275']:.6f}",
                "" if d["p_pmx"] is None else f"{d['p_pmx']:.6e}",
                "" if d["p_combo"] is None else f"{d['p_combo']:.6e}",
                "" if d["p_ms275"] is None else f"{d['p_ms275']:.6e}",
                "" if d["q_pmx"] is None else f"{d['q_pmx']:.6e}",
                "" if d["q_combo"] is None else f"{d['q_combo']:.6e}",
                "" if d["q_ms275"] is None else f"{d['q_ms275']:.6e}",
            ])
    print(f"  Saved LFQ proteome GT: {gt_path} ({len(gt)} genes)")


if __name__ == "__main__":
    main()
