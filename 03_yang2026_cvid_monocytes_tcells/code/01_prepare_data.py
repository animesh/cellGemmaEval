#!/usr/bin/env python3
"""Prepare Parse-scaled healthy CD14+/CD3+ baselines and GSE299706 + MOESM2/4 ground truth for Yang et al. (2026)."""

import csv
import glob
import gzip
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import numpy as np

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
    print("=== Preparing Yang et al. (2026) CVID CD14+ Monocytes & CD3+ T-cells ===")
    snap = find_hf_snapshot()
    parse_md = json.load(open(snap / "decoders/parse/mean_delta_global.json", encoding="utf-8"))
    parse_genes = set(g.upper() for g in parse_md.keys())

    # 1. Load GSE299706_normalized_count.txt.gz
    # S_01..S_05 = CD3_CVID, S_06..S_10 = CD3_control, S_11..S_15 = CD14_CVID, S_16..S_20 = CD14_control
    rna: Dict[str, Dict[str, float]] = {}
    with gzip.open(RAWDIR / "GSE299706_normalized_count.txt.gz", "rt", errors="replace") as f:
        hdr = f.readline().strip().split("\t")
        s_idx = {col: i for i, col in enumerate(hdr)}
        cd3_cvid_i = [s_idx[f"S_{k:02d}"] for k in range(1, 6)]
        cd3_ctrl_i = [s_idx[f"S_{k:02d}"] for k in range(6, 11)]
        cd14_cvid_i = [s_idx[f"S_{k:02d}"] for k in range(11, 16)]
        cd14_ctrl_i = [s_idx[f"S_{k:02d}"] for k in range(16, 21)]
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 21:
                continue
            g = parts[0].strip().upper()
            if not g:
                continue
            try:
                vals = [float(x) for x in parts[1:21]]
            except ValueError:
                continue
            c3_cvid = float(np.mean([vals[i - 1] for i in cd3_cvid_i]))
            c3_ctrl = float(np.mean([vals[i - 1] for i in cd3_ctrl_i]))
            c14_cvid = float(np.mean([vals[i - 1] for i in cd14_cvid_i]))
            c14_ctrl = float(np.mean([vals[i - 1] for i in cd14_ctrl_i]))
            rna[g] = {
                "cd3_ctrl": c3_ctrl,
                "cd3_cvid": c3_cvid,
                "cd3_log2fc": math.log2((c3_cvid + 1.0) / (c3_ctrl + 1.0)),
                "cd14_ctrl": c14_ctrl,
                "cd14_cvid": c14_cvid,
                "cd14_log2fc": math.log2((c14_cvid + 1.0) / (c14_ctrl + 1.0)),
            }
    print(f"  GSE299706 RNA-seq loaded: {len(rna)} genes")

    # Export Parse-scaled healthy baselines (Table M.4 Target Library Depth = 52,998)
    target_depth_parse = 52998.0
    for cell_key, out_name in [("cd14_ctrl", "cd14_healthy_parse_baseline.tsv"), ("cd3_ctrl", "cd3_healthy_parse_baseline.tsv")]:
        tot = sum(rna[g][cell_key] for g in parse_genes if g in rna)
        out_p = PREPDIR / out_name
        with open(out_p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["gene", "log1p_expr"])
            for g in sorted(parse_genes):
                raw_c = rna[g][cell_key] if g in rna else 0.0
                v = math.log1p(raw_c * (target_depth_parse / tot)) if tot > 0 else 0.0
                w.writerow([g, f"{v:.6f}"])
        print(f"  Wrote {out_p.name}")

    # 2. Load MOESM2 (DESeq2 DEGs) and MOESM4 (Proteomics DEPs)
    m2 = read_xlsx_sheets(RAWDIR / "MOESM2.xlsx")
    m4 = read_xlsx_sheets(RAWDIR / "MOESM4.xlsx")

    def parse_deg_sheet(rows):
        out = {}
        for r in rows[1:]:
            if len(r) < 4 or not r[0].strip():
                continue
            try:
                out[r[0].strip().upper()] = (float(r[2]), float(r[3]))
            except ValueError:
                continue
        return out

    def parse_dep_sheet(rows):
        out = {}
        for r in rows[1:]:
            if len(r) < 5 or not r[0].strip():
                continue
            try:
                out[r[0].strip().upper()] = (float(r[4]), float(r[3]))
            except ValueError:
                continue
        return out

    cd14_deg = parse_deg_sheet(m2["CD14 CVID_Comp_vs_control"])
    cd3_deg = parse_deg_sheet(m2["CD3  CVID_Comp_vs_control"])
    cd14_dep = parse_dep_sheet(m4["CD14 CVID_Comp_vs_control"])
    cd3_dep = parse_dep_sheet(m4["CD3  CVID_Comp_vs_control"])
    print(f"  MOESM2 DEGs: CD14={len(cd14_deg)}, CD3={len(cd3_deg)}")
    print(f"  MOESM4 DEPs: CD14={len(cd14_dep)}, CD3={len(cd3_dep)}")

    for cell, rna_key, deg_map, dep_map in [
        ("cd14", "cd14_log2fc", cd14_deg, cd14_dep),
        ("cd3", "cd3_log2fc", cd3_deg, cd3_dep),
    ]:
        all_g = sorted(set(rna.keys()) | set(deg_map.keys()) | set(dep_map.keys()))
        gt_p = PREPDIR / f"paper4_{cell}_gt.tsv"
        with open(gt_p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["gene", "gse_rna_log2fc", "deg_rna_log2fc", "deg_rna_padj", "dep_prot_log2fc", "dep_prot_padj"])
            for g in all_g:
                w.writerow([
                    g,
                    f"{rna[g][rna_key]:.6f}" if g in rna else "",
                    f"{deg_map[g][0]:.6f}" if g in deg_map else "",
                    f"{deg_map[g][1]:.6e}" if g in deg_map else "",
                    f"{dep_map[g][0]:.6f}" if g in dep_map else "",
                    f"{dep_map[g][1]:.6e}" if g in dep_map else "",
                ])
        print(f"  Saved {gt_p.name} ({len(all_g)} genes)")


if __name__ == "__main__":
    main()
