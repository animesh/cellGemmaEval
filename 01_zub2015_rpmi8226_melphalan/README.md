# Study 01 — Zub et al. (2015): Acquired Melphalan Resistance in `RPMI8226` Multiple Myeloma

## Paper Citation

> **Zub KA, Sousa MMLd, Sarno A, Sharma A, Demirovic A, Rao S, Young C, Aas PA, Ericsson I, Sundan A, Jensen ON, Slupphaug G** (2015). *Modulation of Cell Metabolic Pathways and Oxidative Stress Signaling Contribute to Acquired Melphalan Resistance in Multiple Myeloma Cells.* **PLoS ONE** 10(3): e0119857.
> DOI: [10.1371/journal.pone.0119857](https://doi.org/10.1371/journal.pone.0119857)

## Experimental Context & Training-Distribution Fit

* **Cell line:** `RPMI8226` (melphalan-sensitive) and `RPMI8226-LR5` (chronically adapted melphalan-resistant) multiple myeloma cells.
* **Perturbation:** Melphalan (L-phenylalanine mustard; SMILES `C1=CC(=CC=C1C[C@@H](C(=O)O)N)N(CCCl)CCCl`) at `5.0 µM` and `50.0 µM`.
* **Distribution status:** **Out-of-distribution** — neither `RPMI8226` nor Melphalan appears in CellGemma's Tahoe-100M / Parse 10M / L1000 training corpora, and the study measures **chronic acquired resistance** (`LR5` vs. parental) alongside 6 h acute exposure (`GSE60970`).

## Folder Structure

```text
01_zub2015_rpmi8226_melphalan/
├── README.md
├── RESULTS.md                        # Script map, download provenance, evaluation tables & summary
├── code/
│   ├── cellgemmaRun.py               # CellGemma inference & decoder utilities
│   ├── 00_download_data.sh           # Downloads GSE60970, GPL6947, S1 SILAC, S2 DEGs & PubChem SMILES
│   ├── 01_prepare_data.py            # Parses GSE60970 + GPL6947 + S1 SILAC + S2 Illumina -> baselines & GT
│   ├── 02_run_predictions.py         # Runs 4 CellGemma conditions (sensitive/LR5, 5/50 uM, tahoe & l1000)
│   ├── 02_run_predictions.sh         # SLURM A100 submission script
│   └── 03_evaluate.py                # Computes Pearson/Spearman/sign accuracy & Zub hallmark pathway table
├── data/
│   ├── raw/
│   │   ├── GSE60970_series_matrix.txt.gz  # GEO transcriptome (24 samples, Illumina HumanHT-12 v3)
│   │   ├── GPL6947.annot.gz               # Illumina HumanHT-12 v3 probe-to-gene annotation
│   │   ├── S1_Table.txt                   # MaxQuant SILAC proteomics (LR5 Heavy / RPMI8226 Light; PXD001276)
│   │   ├── S2_Table.csv                   # Published Illumina DEG table (LrC-C and LrT-T)
│   │   └── melphalan_pubchem.json         # PubChem SMILES & metadata for Melphalan
│   └── prepared/
│       ├── rpmi8226_sensitive_baseline.tsv
│       ├── rpmi8226_lr5_resistant_baseline.tsv
│       └── zub2015_ground_truth.tsv
└── results/
    ├── predictions/                  # 4 condition ensemble TSVs + summary JSONs
    ├── analysis/
    │   ├── metrics_summary.json
    │   └── hallmark_pathway_comparison.tsv
    └── logs/                         # Original Saga SLURM logs (Jobs 21607011 & 21610159)
```

## Running the Pipeline

Run all commands from inside `01_zub2015_rpmi8226_melphalan/`:

```bash
# 0. Download raw public data from GEO, PLoS ONE, and PubChem into data/raw/
bash code/00_download_data.sh

# 1. Prepare baselines and unified transcriptome/proteome ground truth from data/raw/
python3 code/01_prepare_data.py

# 2. Submit CellGemma A100 GPU inference job on Saga (4 conditions, ~1.5 h total)
sbatch code/02_run_predictions.sh

# 3. Evaluate predictions against GSE60970 transcriptome, S2 DEGs, and S1 SILAC proteome
python3 code/03_evaluate.py
```

See [`RESULTS.md`](./RESULTS.md) for the script-by-script workflow, marker-level comparisons, and detailed results.

Override defaults if running on another cluster:
`PROJECT_DIR=/path/to/proj SIF_IMAGE=/path/to/cellgemma.sif HF_CACHE_DIR=/path/to/hf sbatch code/02_run_predictions.sh`

## Summary of Results (`results/analysis/metrics_summary.json`)

| CellGemma Condition (`[S1]` Stage-1 vote score) | Acute 6 h mRNA `8226_T vs C` (sign / MCC / `Fisher p`) | Chronic mRNA `LR5 vs 8226` (sign / MCC / `Fisher p`) | Chronic Proteome `S1 SILAC` (`50.7%` UP; sign / `BalAcc` / MCC / `Fisher p`) |
|---|---|---|---|
| `sens_melphalan_5uM_tahoe` (3 reps) | 39.8% / −0.166 / `4.5e-11` | 54.8% / +0.098 / `2.3e-4` | **61.1% / 61.1% / +0.223 / `2.4e-3`** (`n=193`, `ρ=+0.185`) |
| `sens_melphalan_50uM_tahoe` (3 reps) | 36.7% / −0.232 / `5.9e-21` | 53.1% / +0.073 / `6.8e-3` | 56.5% / 56.4% / +0.127 / `7.2e-2` (`n=209`, `ρ=+0.159`) |
| `sens_melphalan_5uM_l1000` (3 reps) | 36.1% / −0.242 / `2.6e-19` | 50.1% / +0.002 / `0.96` | 52.2% / 52.4% / +0.051 / `0.56` (`n=203`) |
| `res_lr5_melphalan_50uM_tahoe` (2 reps) | 41.8% / −0.140 / `2.1e-7` | 56.7% / +0.134 / `2.6e-6` | 50.0% / 50.0% / +0.000 / `1.00` (`n=164`) |

### Key Scientific Takeaways

* **Out-of-distribution failure on acute response:** Neither `RPMI8226` nor Melphalan appears in CellGemma's training corpora. Predictions are anti-correlated with 6 h acute Melphalan mRNA (`36–42%`, `p <= 4.5e-11`) and miss the paper's central resistance mechanisms (`AKR1C2`/`AKR1C3`, Warburg glycolysis/PPP switch, and `IL8`/`VEGF` oxidative stress remodeling).
* **Modest positive association on chronic `LR5` proteome:** Under `[S1]`, `sens_melphalan_5uM_tahoe` shows a statistically significant but modest agreement with the balanced `S1` SILAC proteome (`61.1%`, `MCC = +0.223`, `Fisher p = 2.4e-3`). See [`RESULTS.md`](./RESULTS.md) for details.
