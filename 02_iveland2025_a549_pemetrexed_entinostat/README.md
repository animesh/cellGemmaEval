# Study 02 — Iveland et al. (2025): Pemetrexed & Entinostat (`MS-275`) in `A549` NSCLC

## Paper Citation

> **Iveland TS, Hagen L, de Sousa MML, Liabakk NB, Aas PA, Sharma A, Kavli B, Slupphaug G** (2025). *Cytotoxic mechanisms of pemetrexed and HDAC inhibition in non-small cell lung cancer cells involving ribonucleotides in DNA.* **Scientific Reports** 15, doi:[10.1038/s41598-025-86007-w](https://doi.org/10.1038/s41598-025-86007-w)

## Experimental Context & Training-Distribution Fit

* **Cell line:** `A549` (`CVCL_0023`, human lung adenocarcinoma) — in-distribution (present in CellGemma's Tahoe-100M training corpus; Tahoe-100M `A549` DMSO control cells from shard `00241` are used as baselines at Table M.4 library depth `1,543`).
* **Perturbations:**
  * **Pemetrexed (`PMX`, `0.5 µM`)** — in-distribution antifolate (`TYMS`/`DHFR`/`GART` inhibitor).
  * **Entinostat (`MS-275`, `5.0 µM`)** — class I HDAC1/HDAC3 inhibitor.
  * **Combination (`PMX 0.5 µM + MS-275 5.0 µM`)** — experimentally administered sequentially (`12 h → 48 h`) in thymidine-free DMEM.
  * **`UNG` knockout** (baseline run).
* **Ground truth:** Global label-free quantitative (LFQ) proteomics from `MOESM6.xlsx` (`6,208` quantified proteins; significant DEPs defined as `p < 0.05 & |log2FC| >= 0.5`: `PMX = 592`, `MS-275 = 714`, `Combo = 1,193`).

## Folder Structure

```text
02_iveland2025_a549_pemetrexed_entinostat/
├── README.md
├── RESULTS.md                        # Script map, download provenance, evaluation tables & summary
├── code/
│   ├── cellgemmaRun.py               # CellGemma inference & decoder utilities
│   ├── 00_download_data.sh           # Downloads MOESM5/6, PubChem JSONs & Tahoe-100M A549 DMSO cells
│   ├── 01_prepare_data.py            # Builds Tahoe A549 DMSO baseline, 10-cell JSON & MOESM6 LFQ GT
│   ├── 02_run_baseline.py            # Minimal-prompt baseline (PMX, MS-275, Combo, UNG KO; T=0.7, M=2)
│   ├── 02_run_baseline.sh            # SLURM A100 script for baseline run
│   ├── 03_run_tuned_sweep.py         # Rich Table M.1 prompts + T={0.0,0.3,0.7}, M={1,5,10} + multicell10
│   ├── 03_run_tuned_sweep.sh         # SLURM A100 script for tuned sweep (~40 min on A100)
│   └── 04_evaluate.py                # Section M.3.3 + Hallmark evaluator (Stage-1 [S1] vs Stage-2 [S2])
├── data/
│   ├── raw/
│   │   ├── MOESM5.xlsx                    # Published supplement 5
│   │   ├── MOESM6.xlsx                    # Published LFQ proteomics table (6,208 proteins)
│   │   ├── tahoe_a549_dmso_cells.parquet  # 36 real Tahoe-100M A549 (CVCL_0023) DMSO control cells
│   │   ├── gene_metadata.parquet          # Tahoe-100M gene token-to-symbol map
│   │   ├── sample_metadata.parquet        # Tahoe-100M sample metadata
│   │   ├── pemetrexed.json / entinostat.json
│   │   └── article.html
│   └── prepared/
│       ├── a549_tahoe_dmso_baseline.tsv   # Pseudobulk A549 DMSO baseline (depth 1,543)
│       ├── a549_10cells_tahoe.json        # 10 individual A549 DMSO cells for multicell10 averaging
│       └── paper1_proteome_gt.tsv         # Parsed LFQ proteome log2FC, p-values, q-values
└── results/
    ├── predictions_baseline/         # 4 baseline ensemble TSVs + summary JSONs
    ├── predictions_tuned/            # 11 tuned sweep TSVs + summary JSONs
    ├── analysis/
    │   ├── paper1_metrics.json
    │   └── tuned_eval_p1.json
    └── logs/                         # Original Saga SLURM logs (Jobs 21628876 & 21688673)
```

## Running the Pipeline

Run all commands from inside `02_iveland2025_a549_pemetrexed_entinostat/`:

```bash
# 0. Download MOESM5/6, PubChem drug metadata, and Tahoe-100M A549 DMSO cells into data/raw/
bash code/00_download_data.sh

# 1. Prepare A549 Tahoe baselines (pseudobulk + 10 single cells) and LFQ proteome ground truth
#    (requires pyarrow on host Python for reading parquet files)
python3 code/01_prepare_data.py

# 2. Submit baseline CellGemma run on Saga A100
sbatch code/02_run_baseline.sh

# 3. Submit tuned rich-prompt / hyperparameter / multicell10 sweep on Saga A100 (~40 min)
sbatch code/03_run_tuned_sweep.sh

# 4. Evaluate before-vs-after tuning using Section M.3.3 & Hallmark pathway metrics
python3 code/04_evaluate.py
```

See [`RESULTS.md`](./RESULTS.md) for the script-by-script workflow, marker-level comparisons, and detailed results.

## Summary of Baseline vs. Tuned Results (`results/analysis/tuned_eval_p1.json`)

| Drug & Setting | Score | Rep `r` | Top-200 Enrich (`p`) | `DE ρ` (called `ρ`) | `allSig D_match` (`BalAcc`, MCC, `Fisher p`) |
|---|---|---|---|---|---|
| **PMX 0.5 µM** Baseline (`T=0.7, M=2`) | `[S1]` | 0.79 | 26 (`1.33×`, `p=0.076`) | +0.042 (+0.146) | 71.1% (63.1%, +0.287, `p=0.108`, `n=38`) |
| **PMX 0.5 µM** Tuned (`T=0.3, M=5`) | `[S1]` | **0.85** | 27 (`1.39×`, `p=0.049`) | +0.065 (+0.117) | 74.5% (65.4%, +0.343, `p=0.046`, `n=47`) |
| **PMX 0.5 µM** Tuned (`T=0.7, M=10`) | `[S1]` | 0.76 | 27 (`1.39×`, `p=0.049`) | **+0.083 (+0.246)** | **75.9% (69.4%, +0.429, `p=4.97e-3`, `n=54`)** |
| **PMX 0.5 µM** `multicell10` (`T=0.3`) | `[S1]` | 0.50 | **31 (`1.59×`, `p=5.8e-3`)** | +0.075 (+0.203) | 71.4% (64.4%, +0.329, `p=0.013`, `n=63`) |
| **MS-275 5 µM** Tuned (`T=0.3, M=5`) | `[S1]` | **0.68** | 16 (`0.68×`, `p=0.97`) | +0.021 (−0.030) | 47.3% (45.9%, −0.081, `p=0.34`, `n=165`) |
| **MS-275 5 µM** Tuned (`T=0.3, M=5`) | `[S2]` | **0.68** | 18 (`0.76×`, `p=0.92`) | +0.137 (+0.123) | 57.0% (58.1%, +0.161, `p=0.052`, `n=158`) |
| **PMX + MS-275 Combo** Tuned (`T=0.7, M=10`) | `[S1]` | 0.75 | 35 (`0.89×`, `p=0.81`) | +0.050 (+0.020) | 29.4% (37.8%, −0.244, `p=0.062`, `n=68`) |

### Key Scientific Takeaways

* **In-distribution `PMX 0.5 µM` reaches statistical significance after tuning:** On the balanced `PMX` proteome (`51.6%` UP), tuning moved `[S1]` from non-significant baseline (`Fisher p = 0.108`) to statistically significant directional agreement (`D_match = 75.9%`, `BalAcc = 69.4%`, `MCC = +0.429`, `Fisher p = 4.97e-3`) and Top-200 enrichment (`multicell10`: `1.59×`, `p = 5.8e-3`). Stage-2 `[S2]` directional accuracy remained at chance (`42.6%`, `p = 0.39`).
* **`MS-275` and sequential `Combo` are not significantly replicated:** Neither `[S1]` (`p >= 0.05`) nor `[S2]` (best `p = 0.052`) reached significance on `MS-275`, and `Combo` failed (`MCC = -0.244`) because thymidine-free DMEM, sequential `12 h → 48 h` dosing, and post-translational `UNG2` degradation are outside Tahoe-100M's perturbation regime. See [`RESULTS.md`](./RESULTS.md) for details.
