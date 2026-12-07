# Study 03 — Yang et al. (2026): CVID `CD14+` Monocytes & `CD3+` T-Cells

## Paper Citation

> **Yang M, Kaarbø M, Myhre V, Fevang B, Sousa MMLd, Michelsen AE, Fraz MSA, Sharma A, Mollnes TE, Ueland T, Aukrust P, Bjørås M, Jørgensen SF** (2026). *Distinct Proteomic and Transcriptomic Profiles in T-cells and Monocytes in Patients with Common Variable Immunodeficiency: an Exploratory Study.* **Journal of Clinical Immunology** (2026).
> DOI: [10.1007/s10875-026-02016-y](https://doi.org/10.1007/s10875-026-02016-y)

## Experimental Context & Training-Distribution Fit

* **Cell types:** Primary human `CD14+` classical monocytes and `CD3+` T-cells from peripheral blood (PBMC) — in-distribution for CellGemma's `Parse 10M PBMC` cytokine-perturbation corpus (`parse` decoder).
* **Perturbation modeling:** Healthy control monocyte/T-cell baselines from `GSE299706` (`S_16..S_20` CD14⁺, `S_06..S_10` CD3⁺; normalized to Parse Table M.4 library depth `52,998`, plus `BatchNorm`-aligned `1.713×` scaling in the tuned sweep) perturbed with CVID-driving cytokines (`IFN-γ`, `IFN-α2`, `TNF`, `IFN-γ + TNF`, and the triple cocktail `IFN-γ + IFN-α2 + TNF`).
* **Ground truth:** Both **bulk RNA-seq** (`GSE299706_normalized_count.txt.gz` + `MOESM2.xlsx` DESeq2 DEGs: `390` CD14 / `463` CD3) and **proteomics** (`MOESM4.xlsx` DEPs: `156` CD14 / `33` CD3; `n = 154` mapped in `parse` vocabulary).

## Folder Structure

```text
03_yang2026_cvid_monocytes_tcells/
├── README.md
├── RESULTS.md                        # Script map, download provenance, evaluation tables & summary
├── code/
│   ├── cellgemmaRun.py               # CellGemma inference & decoder utilities
│   ├── 00_download_data.sh           # Downloads GSE299706 RNA-seq, MOESM2/3/4 & article HTML
│   ├── 01_prepare_data.py            # Builds Parse-scaled healthy baselines & unified RNA+Proteome GT
│   ├── 02_run_baseline.py            # Baseline cytokine runs (CD14 IFNG/IFNA2/TNF/combo, CD3 IFNG)
│   ├── 02_run_baseline.sh            # SLURM A100 script for baseline run
│   ├── 03_run_tuned_sweep.py         # BatchNorm-aligned + rich CD14 meta + T/M + TRIPLE cocktail sweep
│   ├── 03_run_tuned_sweep.sh         # SLURM A100 script for tuned sweep (~70 min on A100)
│   └── 04_evaluate.py                # Section M.3.3 + Hallmark evaluator (RNA-seq & Proteomics, [S1] vs [S2])
├── data/
│   ├── raw/
│   │   ├── GSE299706_normalized_count.txt.gz  # GEO bulk RNA-seq counts (20 samples)
│   │   ├── GSE299706_series_matrix.txt.gz     # GEO series metadata
│   │   ├── MOESM2.xlsx                        # DESeq2 RNA-seq DEGs (CD14 & CD3)
│   │   ├── MOESM3.xlsx                        # Pathway enrichment supplement
│   │   ├── MOESM4.xlsx                        # Proteomics DEPs (CD14 & CD3)
│   │   └── article.html
│   └── prepared/
│       ├── cd14_healthy_parse_baseline.tsv
│       ├── cd3_healthy_parse_baseline.tsv
│       ├── paper4_cd14_gt.tsv
│       └── paper4_cd3_gt.tsv
└── results/
    ├── predictions_baseline/         # 5 baseline ensemble TSVs + summary JSONs
    ├── predictions_tuned/            # 11 tuned sweep TSVs + summary JSONs
    ├── analysis/
    │   ├── paper4_metrics.json
    │   └── tuned_eval_p4.json
    └── logs/                         # Original Saga SLURM logs (Jobs 21628877 & 21687032)
```

## Running the Pipeline

Run all commands from inside `03_yang2026_cvid_monocytes_tcells/`:

```bash
# 0. Download GSE299706 RNA-seq and MOESM2/3/4 tables into data/raw/
bash code/00_download_data.sh

# 1. Prepare Parse-scaled healthy CD14+/CD3+ baselines and unified RNA-seq + proteomics GT
python3 code/01_prepare_data.py

# 2. Submit baseline CellGemma cytokine run on Saga A100
sbatch code/02_run_baseline.sh

# 3. Submit tuned BatchNorm-aligned + rich-metadata + TRIPLE-cocktail sweep on Saga A100 (~70 min)
sbatch code/03_run_tuned_sweep.sh

# 4. Evaluate before-vs-after tuning against GSE299706/MOESM2 RNA-seq AND MOESM4 proteomics
python3 code/04_evaluate.py
```

See [`RESULTS.md`](./RESULTS.md) for the script-by-script workflow, marker-level comparisons, and detailed results.

## Summary of Baseline vs. Tuned Results (`results/analysis/tuned_eval_p4.json`)

| Condition (`[S1]` score) | RNA Top-200 (`p`) | RNA `D_match` (`BalAcc`, MCC, `Fisher p`) | Prot Genome-wide Top-200 (`p`, AUC) | Prot `D_match` (`Fisher p`, `98.1%` UP) |
|---|---|---|---|---|
| `CD14+ IFNG` Base (`T=0.7, M=2`) | 7 (`1.78×`, `0.10`) | 81.4% (71.5%, +0.350, `2.4e-3`) | 1 (`0.60×`, `0.82`, 0.621) | 72.1% (`0.092`) |
| **`CD14+ IFNG` Tuned (`T=0.7, M=10`)** | **19 (`4.83×`, `1.6e-8`)** | **86.7% (82.8%, +0.533, `9.4e-5`)** | **10 (`5.95×`, `7.5e-6`, 0.608)** | 80.4% (`0.214`) |
| **`CD14+ IFNG+TNF` Tuned (`T=0.3, M=5`)** | **18 (`4.57×`, `8.6e-8`)** | 84.3% (74.8%, +0.406, `4.3e-3`) | **12 (`7.14×`, `1.3e-7`, 0.595)** | 85.4% (`0.167`) |
| `CD14+ TRIPLE` Tuned (`T=0.3, M=5`) | 11 (`2.79×`, `2.1e-3`) | 84.0% (71.5%, +0.358, `6.5e-3`) | 6 (`3.57×`, `6.9e-3`, 0.592) | 91.7% (`0.104`) |
| `CD14+ TNF` Tuned (`T=0.7, M=10`) | 7 (`1.78×`, `0.10`) | 83.4% (54.2%, +0.084, `0.385`) | 3 (`1.79×`, `0.24`, 0.581) | 58.8% (`1.000`) |
| `CD3+ IFNG` Base (`T=0.7, M=2`) | 4 (`0.79×`, `0.75`) | 63.9% (54.2%, +0.180, `0.292`) | 0 (`0.00×`, `1.00`, 0.524) | 83.3% (`1.000`, `n=6`) |

### Key Scientific Takeaways

* **Validated `CD14+` monocyte signal:** Tuned `IFNG` (`T=0.7, M=10`) achieves statistically significant RNA Top-200 DEG enrichment (`4.83×`, `p = 1.55e-8`) and bidirectional agreement (`BalAcc = 82.8%`, `MCC = +0.533`, `Fisher p = 9.38e-5`) even against the `85.2%` UP base rate. On proteomics (`MOESM4`, `FDR <= 0.20`), genome-wide Top-200 prioritization is highly significant after tuning (`IFNG+TNF`: `12/154 = 7.14×, p = 1.27e-7`; `IFNG`: `10/154 = 5.95×, p = 7.51e-6`), while raw proteomics directional match (`80–91.7%`) is not significant (`Fisher p > 0.10`) because `98.1%` (`151/154`) of `MOESM4` proteins are upregulated.
* **Negative controls & limitations:** `TNF` alone on `CD14+` RNA (`BalAcc = 54.2%`, `Fisher p = 0.385`), `CD3+` T-cell `IFNG` (`BalAcc = 54.2%`, `Fisher p = 0.292`), and all Stage-2 `[S2]` directional scores (`45–53%`, `MCC ≈ 0`, `Fisher p >= 0.38`) are not statistically significant. See [`RESULTS.md`](./RESULTS.md) for details.
