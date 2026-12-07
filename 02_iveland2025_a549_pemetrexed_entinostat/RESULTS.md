# Results & Reproducibility Report — Study 02: Iveland et al. (2025)

**Paper:** Iveland TS, Hagen L, de Sousa MML, Liabakk NB, Aas PA, Sharma A, Kavli B, Slupphaug G (2025). *Cytotoxic mechanisms of pemetrexed and HDAC inhibition in non-small cell lung cancer cells involving ribonucleotides in DNA.* **Scientific Reports** 15 · DOI: [10.1038/s41598-025-86007-w](https://doi.org/10.1038/s41598-025-86007-w)
**Model Evaluated:** Google DeepMind `google/cellgemma-e4b` (`tahoe` decoder with Tahoe-100M `A549` / `CVCL_0023` DMSO baselines)

---

## 1. End-to-End Pipeline & Script Map

| Step | Script | Command (from study root) | Role & Inputs → Outputs | Compute / Recorded Run |
|---|---|---|---|---|
| **0. Download** | [`code/00_download_data.sh`](./code/00_download_data.sh) | `bash code/00_download_data.sh` | Downloads `MOESM5.xlsx`, `MOESM6.xlsx` (LFQ proteome), PubChem JSONs for Pemetrexed & Entinostat, `article.html`, Tahoe-100M `gene_metadata.parquet` & `sample_metadata.parquet`, and extracts 36 `A549` (`CVCL_0023`) `DMSO_TF` cells from Tahoe shard `00241` → `data/raw/` | Login node (~1–2 min; requires `pyarrow` to filter parquet) |
| **1. Prepare** | [`code/01_prepare_data.py`](./code/01_prepare_data.py) | `python3 code/01_prepare_data.py` | Aggregates the 36 Tahoe `A549` DMSO cells into a pseudobulk baseline at Table M.4 library depth `1,543` (`a549_tahoe_dmso_baseline.tsv`), exports 10 individual cells (`a549_10cells_tahoe.json`), and parses `MOESM6.xlsx` LFQ proteome (`6,208` proteins; missing values marked `-100` excluded) → `data/prepared/paper1_proteome_gt.tsv` | Login node (~5 s) |
| **2. Predict (Baseline)** | [`code/02_run_baseline.sh`](./code/02_run_baseline.sh) → [`code/02_run_baseline.py`](./code/02_run_baseline.py) | `sbatch code/02_run_baseline.sh` | Minimal-prompt baseline (`T=0.7`, `M=2`, `max_new_tokens=8192`) for `PMX 0.5 µM`, `MS-275 5.0 µM`, `PMX+MS-275 Combo`, and `UNG KO` → `results/predictions_baseline/` | Saga `a100` GPU (Job `21628876`, logs in `results/logs/`) |
| **3. Predict (Tuned Sweep)** | [`code/03_run_tuned_sweep.sh`](./code/03_run_tuned_sweep.sh) → [`code/03_run_tuned_sweep.py`](./code/03_run_tuned_sweep.py) | `sbatch code/03_run_tuned_sweep.sh` | Table M.1 MoA + `CVCL_0023` metadata prompts, `max_new_tokens=4096`, batched `num_return_sequences=5`, sweeping `T=0.0 (M=1)`, `T=0.3 (M=5)`, `T=0.7 (M=10)` for `PMX`, `MS-275`, `Combo` + `multicell10` (10 individual `A549` cells at `T=0.3`) → `results/predictions_tuned/` (11 TSVs + summary JSONs) | Saga `a100` GPU (Job `21688673`, 40.5 min, exit `0`, logs in `results/logs/`) |
| **4. Evaluate** | [`code/04_evaluate.py`](./code/04_evaluate.py) | `python3 code/04_evaluate.py` | Computes Section M.3.3 metrics (Top-200 enrichment + hypergeometric `p`, DE Spearman `ρ`, Top-100 & All-Sig `D_match`, Balanced Accuracy, MCC, Fisher's exact `2×2` `p`) for both Stage-1 signed rank (`[S1]`) and Stage-2 residual (`[S2]`) + Hallmark panels → `results/analysis/tuned_eval_p1.json` | Login node (~10 s) |

*Note on vote counts:* In the already-saved `results/predictions_tuned/*.tsv` files from Job `21688673`, duplicate autoregressive gene emissions within a draw were summed into `up_votes`/`down_votes` (`19` genes in `p1_pmx_rich_T07_M10.tsv` exceeded `n_reps = 10`, with `0.00%` up/down sign conflicts so directional signs were unaffected). `code/03_run_tuned_sweep.py` has been patched to deduplicate genes per draw on any future re-run.

### Downloaded Raw Data Provenance (`code/00_download_data.sh`)

| File in `data/raw/` | Public Source | Size | Contents |
|---|---|---|---|
| `MOESM6.xlsx` | Springer Nature (`41598_2025_86007_MOESM6_ESM.xlsx`) | 1.7 MB | Global LFQ proteome (`6,208` quantified proteins; `PMX`, `MS-275`, `Combo` vs. control log2FC, p, q) |
| `MOESM5.xlsx` | Springer Nature (`41598_2025_86007_MOESM5_ESM.xlsx`) | 13 KB | Published supplement 5 |
| `tahoe_a549_dmso_cells.parquet` | Hugging Face `tahoebio/Tahoe-100M` (`train-00241-of-03388.parquet`) | 143 KB | 36 `A549` (`CVCL_0023`) `DMSO_TF` control cells (`sample=smp_1973`, `plate5`) |
| `gene_metadata.parquet` / `sample_metadata.parquet` | Hugging Face `tahoebio/Tahoe-100M/metadata/` | 1.4 MB | Tahoe token-ID to HGNC gene symbol map & plate/sample metadata |
| `pemetrexed.json` / `entinostat.json` | PubChem REST API | 0.5 KB | Verified SMILES for Pemetrexed & Entinostat (`MS-275`) |
| `article.html` | `nature.com/articles/s41598-025-86007-w` | 616 KB | Open-access article HTML & citation metadata |

---

## 2. Quantitative Evaluation Summary (`results/analysis/tuned_eval_p1.json`)

Evaluated against `MOESM6.xlsx` LFQ proteome significant DEPs (`p < 0.05 & |log2FC| >= 0.5`; overlapping Tahoe vocabulary `M = 5,892`):

### A. Pemetrexed (`PMX 0.5 µM` — In-Distribution Drug & Cell Line; GT balance: `296` UP / `278` DN = `51.6%` UP)

| Setting | Score | Rep `r` | Top-200 Hits (Enrich, `p`) | `DE ρ` (called `ρ`) | `top100 D_match` (`n`) | `allSig D_match` (`BalAcc`, MCC, `Fisher p`, `n`) |
|---|---|---|---|---|---|---|
| Baseline minimal (`T=0.7, M=2`) | `[S1]` | 0.79 | 26 (`1.33×`, `p=7.6e-2`) | +0.042 (+0.146) | 75.0% (`8`) | 71.1% (63.1%, +0.287, `p=1.08e-1`, `38`) |
| Baseline minimal (`T=0.7, M=2`) | `[S2]` | 0.79 | 28 (`1.44×`, `p=3.0e-2`) | +0.021 (+0.021) | 50.0% (`8`) | 55.3% (49.4%, −0.013, `p=1.00`, `38`) |
| Tuned rich (`T=0.0, M=1` greedy) | `[S1]` | — | 27 (`1.39×`, `p=4.9e-2`) | +0.057 (+0.181) | 77.8% (`9`) | 73.8% (66.2%, +0.351, `p=4.59e-2`, `42`) |
| Tuned rich (`T=0.3, M=5`) | `[S1]` | **0.85** | 27 (`1.39×`, `p=4.9e-2`) | +0.065 (+0.117) | 77.8% (`9`) | 74.5% (65.4%, +0.343, `p=4.55e-2`, `47`) |
| **Tuned rich (`T=0.7, M=10`)** | **`[S1]`** | 0.76 | 27 (`1.39×`, `p=4.9e-2`) | **+0.083 (+0.246)** | **80.0% (`10`)** | **75.9% (69.4%, +0.429, `p=4.97e-3`, `54`)** |
| Tuned rich (`T=0.7, M=10`) | `[S2]` | 0.76 | 29 (`1.49×`, `p=1.8e-2`) | +0.001 (−0.024) | 40.0% (`10`) | 42.6% (41.7%, −0.157, `p=3.87e-1`, `54`) |
| Tuned `multicell10` (`T=0.3`) | `[S1]` | 0.50 | **31 (`1.59×`, `p=5.8e-3`)** | +0.075 (+0.203) | 75.0% (`12`) | 71.4% (64.4%, +0.329, `p=1.29e-2`, `63`) |

### B. Entinostat (`MS-275 5.0 µM`, `56.4%` UP) & Sequential Combo (`PMX + MS-275`, `28.5%` UP / `71.5%` DN)

| Drug & Setting | Score | Rep `r` | Top-200 Hits (Enrich, `p`) | `DE ρ` (called `ρ`) | `top100 D_match` (`n`) | `allSig D_match` (`BalAcc`, MCC, `Fisher p`, `n`) |
|---|---|---|---|---|---|---|
| `MS-275` Baseline (`T=0.7, M=2`) | `[S1]` | 0.44 | 18 (`0.76×`, `p=0.92`) | −0.024 (−0.101) | 48.3% (`29`) | 44.1% (42.6%, −0.148, `p=5.14e-2`, `188`) |
| `MS-275` Baseline (`T=0.7, M=2`) | `[S2]` | 0.44 | 26 (`1.10×`, `p=0.33`) | +0.104 (+0.164) | 69.2% (`26`) | 53.8% (56.2%, +0.128, `p=8.87e-2`, `184`) |
| `MS-275` Tuned (`T=0.3, M=5`) | `[S1]` | **0.68** | 16 (`0.68×`, `p=0.97`) | +0.021 (−0.030) | 42.9% (`21`) | 47.3% (45.9%, −0.081, `p=3.39e-1`, `165`) |
| `MS-275` Tuned (`T=0.3, M=5`) | `[S2]` | **0.68** | 18 (`0.76×`, `p=0.92`) | +0.137 (+0.123) | 63.2% (`19`) | 57.0% (58.1%, +0.161, `p=5.18e-2`, `158`) |
| `MS-275` `multicell10` (`T=0.3`) | `[S1]` | 0.36 | 21 (`0.89×`, `p=0.75`) | +0.020 (−0.001) | 54.0% (`50`) | 50.3% (48.8%, −0.023, `p=6.63e-1`, `354`) |
| `Combo` Baseline (`T=0.7, M=2`) | `[S2]` | 0.82 | 32 (`0.81×`, `p=0.92`) | +0.054 (−0.066) | 66.7% (`3`) | 60.3% (57.6%, +0.150, `p=2.75e-1`, `58`) |
| `Combo` Tuned (`T=0.7, M=10`) | `[S1]` | 0.75 | 35 (`0.89×`, `p=0.81`) | +0.050 (+0.020) | 75.0% (`4`) | 29.4% (37.8%, −0.244, `p=6.23e-2`, `68`) |
| `Combo` Tuned (`T=0.7, M=10`) | `[S2]` | 0.75 | 32 (`0.81×`, `p=0.92`) | +0.037 (−0.214) | 50.0% (`4`) | 52.2% (46.3%, −0.068, `p=7.78e-1`, `67`) |

---

## 3. Key Marker Comparison (`MOESM6` LFQ Proteome vs. Tuned Predictions)

| Marker | Pathway | Actual `PMX` (`log2FC`) | Actual `MS-275` (`log2FC`) | Actual `Combo` (`log2FC`) | Tuned `PMX` `[S1]` score | Tuned `MS-275` `[S1]` score |
|---|---|---|---|---|---|---|
| `FDXR` | p53 / DNA damage | **+2.87** | +0.87 | +0.02 | **`+0.136`** | **`+0.202`** |
| `DHFR` | Folate / nucleotide | −0.93 | **−3.73** | −0.81 | `0.000` | **`-0.068`** |
| `TYMS` | Pyrimidine synthesis | +2.14 | **−5.05** | −1.60 | `0.000` | `0.000` |
| `RRM2` | Nucleotide / S-phase | −0.11 | **−6.14** | **−4.82** | `0.000` | `0.000` |
| `TK1` | Salvage nucleotide | +1.02 | **−2.47** | −1.48 | `0.000` | `+0.020` |
| `UNG` | Base excision repair | +0.23 | **−1.47** | **−2.42** | `0.000` | `0.000` |
| `CDKN1A` | p21 cell-cycle arrest | **+2.65** | **+3.07** | **+3.23** | `0.000` | `-0.020` |
| `MKI67` | Proliferation | +0.45 | **−3.10** | −1.49 | `0.000` | `0.000` |
| `PCLAF` | S/G2M replication | +0.85 | **−4.77** | **−4.13** | `0.000` | `0.000` |

---

## 4. Summary & Scientific Interpretation

1. **In-distribution `PMX 0.5 µM` reaches statistical significance only after tuning:** On the well-balanced `PMX` proteome (`51.6%` UP), the minimal baseline was not statistically significant (`allSig D_match = 71.1%`, `BalAcc = 63.1%`, `Fisher p = 0.108`; `top200 = 1.33×, p = 0.076`). With Table M.1 MoA + `CVCL_0023` prompts and `T=0.7, M=10`, `[S1]` became statistically significant on directionality (`D_match = 75.9%`, `BalAcc = 69.4%`, `MCC = +0.429`, `Fisher p = 4.97e-3`, `called ρ = +0.246`) and enrichment (`top200 = 1.39×, p = 0.049`; `multicell10 T0.3`: `1.59×, p = 5.80e-3`).
2. **Stage-1 `[S1]` vs. Stage-2 `[S2]` on `PMX`:** Stage-2 `[S2]` directional accuracy was at chance (`42.6%`, `BalAcc = 41.7%`, `MCC = -0.157`, `Fisher p = 0.39`), confirming `[S1]` should be used for bulk proteomics comparisons.
3. **`MS-275` and `PMX + MS-275` are not significantly replicated:** Under `[S1]`, `MS-275` was null (`44–50%`, `Fisher p >= 0.05`, `top200 p >= 0.50`), and even the highest `[S2]` run (`T0.3 M5`) was borderline (`BalAcc = 58.1%`, `MCC = +0.161`, `Fisher p = 0.0518`, `top200 = 0.76×`). `Combo` failed (`[S1]` `29.4%`, `MCC = -0.244`) because CellGemma predicted `73.5%` UP whereas the experimental sequential combination drove `71.5%` protein downregulation (`TYMS`, `RRM2`, `TK1`, `MKI67`, `PCLAF`, `UNG2`) under thymidine-free DMEM and sequential `12 h → 48 h` dosing.
