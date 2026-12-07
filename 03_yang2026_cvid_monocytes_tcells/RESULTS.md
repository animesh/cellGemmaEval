# Results & Reproducibility Report — Study 03: Yang et al. (2026)

**Paper:** Yang M, Kaarbø M, Myhre V, Fevang B, Sousa MMLd, Michelsen AE, Fraz MSA, Sharma A, Mollnes TE, Ueland T, Aukrust P, Bjørås M, Jørgensen SF (2026). *Distinct Proteomic and Transcriptomic Profiles in T-cells and Monocytes in Patients with Common Variable Immunodeficiency: an Exploratory Study.* **Journal of Clinical Immunology** (2026) · DOI: [10.1007/s10875-026-02016-y](https://doi.org/10.1007/s10875-026-02016-y)
**Model Evaluated:** Google DeepMind `google/cellgemma-e4b` (`parse` 10M PBMC cytokine decoder)

---

## 1. End-to-End Pipeline & Script Map

| Step | Script | Command (from study root) | Role & Inputs → Outputs | Compute / Recorded Run |
|---|---|---|---|---|
| **0. Download** | [`code/00_download_data.sh`](./code/00_download_data.sh) | `bash code/00_download_data.sh` | Downloads GEO `GSE299706` bulk RNA-seq counts & series matrix, Springer Nature `MOESM2.xlsx` (DESeq2 DEGs), `MOESM3.xlsx` (pathways), `MOESM4.xlsx` (proteomics DEPs), and `article.html` → `data/raw/` | Login node (~10 s, `3.1 MB`) |
| **1. Prepare** | [`code/01_prepare_data.py`](./code/01_prepare_data.py) | `python3 code/01_prepare_data.py` | Builds Parse-scaled healthy `CD14+` (`S_16..S_20`) & `CD3+` (`S_06..S_10`) baselines at Table M.4 library depth `52,998` (`cd14_healthy_parse_baseline.tsv`, `cd3_healthy_parse_baseline.tsv`) and unifies `GSE299706` RNA-seq + `MOESM2` DEGs + `MOESM4` DEPs → `data/prepared/paper4_cd14_gt.tsv`, `paper4_cd3_gt.tsv` | Login node (~5 s) |
| **2. Predict (Baseline)** | [`code/02_run_baseline.sh`](./code/02_run_baseline.sh) → [`code/02_run_baseline.py`](./code/02_run_baseline.py) | `sbatch code/02_run_baseline.sh` | Minimal-prompt baseline (`T=0.7`, `M=2`, `max_new_tokens=8192`) for `CD14+` (`IFNG`, `IFNA2`, `TNF`, `IFNG+TNF`) and `CD3+` (`IFNG`) → `results/predictions_baseline/` | Saga `a100` GPU (Job `21628877`, logs in `results/logs/`) |
| **3. Predict (Tuned Sweep)** | [`code/03_run_tuned_sweep.sh`](./code/03_run_tuned_sweep.sh) → [`code/03_run_tuned_sweep.py`](./code/03_run_tuned_sweep.py) | `sbatch code/03_run_tuned_sweep.sh` | `BatchNorm`-aligned baseline (`1.713×` scaling to decoder target `bn0 = 1.4302`), `CD14+` monocyte metadata, `max_new_tokens=4096`, batched `num_return_sequences=5`, sweeping `T=0.0 (M=1)`, `T=0.3 (M=5)`, `T=0.7 (M=10)` for `IFNG`, `TNF`, `IFNG+TNF` + `TRIPLE (IFNG+IFNA2+TNF)` at `T=0.3/0.7 (M=5)` → `results/predictions_tuned/` (11 TSVs + summary JSONs) | Saga `a100` GPU (Job `21687032`, 1h 10m, exit `0`, logs in `results/logs/`) |
| **4. Evaluate** | [`code/04_evaluate.py`](./code/04_evaluate.py) | `python3 code/04_evaluate.py` | Evaluates `CD14+` and `CD3+` predictions against `GSE299706`/`MOESM2` RNA-seq DEGs (`|log2FC| <= 10`) and `MOESM4` proteomics DEPs (genome-wide AUC/Top-200 over `18,330` Parse genes, plus Balanced Accuracy, MCC, Fisher's exact `2×2` `p`) and scores Hallmark panels → `results/analysis/tuned_eval_p4.json` | Login node (~10 s) |

*Note on vote counts:* In the already-saved `results/predictions_tuned/*.tsv` files from Job `21687032`, duplicate autoregressive gene emissions within a draw were summed into `up_votes`/`down_votes` (affecting `< 0.9%` of called genes with mixed up/down signs, so directional signs were unaffected). `code/03_run_tuned_sweep.py` has been patched to deduplicate genes per draw on any future re-run.

### Downloaded Raw Data Provenance (`code/00_download_data.sh`)

| File in `data/raw/` | Public Source / Accession | Size | Contents |
|---|---|---|---|
| `GSE299706_normalized_count.txt.gz` | NCBI GEO (`GSE299706`) | 2.4 MB | Bulk RNA-seq normalized counts (`20` samples: `S_01..S_05` CD3 CVID, `S_06..S_10` CD3 ctrl, `S_11..S_15` CD14 CVID, `S_16..S_20` CD14 ctrl) |
| `GSE299706_series_matrix.txt.gz` | NCBI GEO (`GSE299706`) | 2.5 KB | GEO sample metadata |
| `MOESM2.xlsx` | Springer Nature (`10875_2026_2016_MOESM2_ESM.xlsx`) | 160 KB | DESeq2 RNA-seq DEGs (`390` CD14 / `463` CD3; `284` CD14 genes after excluding `|log2FC| > 10` zero-count artifacts and mapping to Parse) |
| `MOESM3.xlsx` | Springer Nature (`10875_2026_2016_MOESM3_ESM.xlsx`) | 12 KB | Published pathway enrichment table |
| `MOESM4.xlsx` | Springer Nature (`10875_2026_2016_MOESM4_ESM.xlsx`) | 36 KB | Proteomics DEPs (`156` CD14 at `FDR <= 0.20`, of which `2` pass `FDR < 0.05` and `154` map to Parse; `33` CD3) |
| `article.html` | `link.springer.com/article/10.1007/s10875-026-02016-y` | 477 KB | Open-access article HTML & citation metadata |

---

## 2. Quantitative Evaluation Summary (`results/analysis/tuned_eval_p4.json`)

### A. `CD14+` Monocytes vs. `MOESM2` Bulk RNA-Seq DEGs (`242` UP / `41` DN = `85.2%` UP; `|log2FC| <= 10`)

Because `85.2%` of `MOESM2` CD14 DEGs are upregulated, raw `D_match` must be judged alongside **Balanced Accuracy (`BalAcc`), MCC, and Fisher's exact `2×2` `p`**, which test whether CellGemma correctly separates upregulated from downregulated DEGs:

| Condition | Score | Rep `r` | ROC-AUC | Top-200 DEGs (Enrich, `p`) | Raw `D_match` (`n`) | `BalAcc` | MCC | `Fisher 2×2 p` |
|---|---|---|---|---|---|---|---|---|
| `IFNG` Baseline (`T=0.7, M=2, 8192`) | `[S1]` | 0.47 | 0.551 | 7 (`1.78×`, `p=1.01e-1`) | 81.4% (`97`) | 71.5% | +0.350 | `2.41e-03` |
| `IFNG` Baseline (`T=0.7, M=2, 8192`) | `[S2]` | 0.47 | 0.553 | 13 (`3.30×`, `p=1.69e-4`) | 45.5% (`99`) | 42.5% | −0.102 | `3.80e-01` |
| `IFNG` Tuned (`T=0.0, M=1` greedy) | `[S1]` | — | 0.557 | 18 (`4.57×`, `p=8.61e-8`) | 85.0% (`60`) | 72.9% | +0.395 | `1.15e-02` |
| `IFNG` Tuned (`T=0.3, M=5`) | `[S1]` | 0.49 | 0.549 | 16 (`4.06×`, `p=2.20e-6`) | 84.3% (`70`) | 69.4% | +0.338 | `1.76e-02` |
| **`IFNG` Tuned (`T=0.7, M=10`)** | **`[S1]`** | 0.45 | 0.542 | **19 (`4.83×`, `p=1.55e-8`)** | **86.7% (`75`)** | **82.8%** | **+0.533** | **`9.38e-05`** |
| `IFNG` Tuned (`T=0.7, M=10`) | `[S2]` | 0.45 | 0.538 | 14 (`3.56×`, `p=4.27e-5`) | 53.3% (`75`) | 49.5% | −0.007 | `1.00e+00` |
| `IFNG+TNF` Baseline (`T=0.7, M=2`) | `[S1]` | 0.54 | 0.543 | 12 (`3.05×`, `p=6.15e-4`) | 76.7% (`90`) | 75.0% | +0.361 | `1.72e-03` |
| **`IFNG+TNF` Tuned (`T=0.3, M=5`)** | **`[S1]`** | 0.50 | 0.549 | **18 (`4.57×`, `p=8.61e-8`)** | 84.3% (`70`) | 74.8% | +0.406 | `4.29e-03` |
| `IFNG+TNF` Tuned (`T=0.7, M=10`) | `[S1]` | 0.47 | 0.552 | 16 (`4.06×`, `p=2.20e-6`) | 84.0% (`81`) | 71.5% | +0.358 | `6.46e-03` |
| `TRIPLE (G+A+T)` Tuned (`T=0.3, M=5`) | `[S1]` | 0.54 | 0.564 | 11 (`2.79×`, `p=2.07e-3`) | 84.0% (`81`) | 71.5% | +0.358 | `6.46e-03` |
| `TRIPLE (G+A+T)` Tuned (`T=0.7, M=5`) | `[S1]` | 0.51 | 0.559 | 16 (`4.06×`, `p=2.20e-6`) | 85.9% (`78`) | 70.0% | +0.349 | `1.18e-02` |
| `TNF` Baseline (`T=0.7, M=2`) | `[S1]` | 0.44 | 0.579 | 5 (`1.27×`, `p=3.59e-1`) | 82.4% (`119`) | 46.7% | −0.091 | `1.00e+00` |
| `TNF` Tuned (`T=0.0, M=1` greedy) | `[S1]` | — | 0.516 | 1 (`0.25×`, `p=9.82e-1`) | 54.8% (`42`) | 44.9% | −0.053 | `1.00e+00` |
| `TNF` Tuned (`T=0.7, M=10`) | `[S1]` | 0.15 | 0.587 | 7 (`1.78×`, `p=1.01e-1`) | 83.4% (`169`) | 54.2% | +0.084 | `3.85e-01` |

### B. `CD14+` Monocytes vs. `MOESM4` Proteomics DEPs (`FDR <= 0.20`; `151` UP / `3` DN = `98.1%` UP) & Hallmarks

Because `MOESM4` lists only differential proteins and `98.1%` (`151/154`) are upregulated, directional `2×2` Fisher tests are underpowered and **not statistically significant** (`p = 0.10–0.22`; majority baseline `97.9%`, at most `1` called downregulated protein). The statistically valid proteomics test is **genome-wide prioritization (`AUC` and Top-200 enrichment)** over all `18,330` Parse genes:

| Condition (`[S1]`) | Genome-wide Prot AUC | Prot Top-200 Hits (Enrich, `p`) | Raw `D_match` (`n`, `Fisher p`) | `HALLMARK_IFNG` (35) | `HALLMARK_IFNA` (25) | `HALLMARK_TNFA_NFKB` (26) |
|---|---|---|---|---|---|---|
| `IFNG` Baseline (`T=0.7, M=2`) | 0.621 | 1 (`0.60×`, `p=8.17e-1`) | 72.1% (`68`, `p=0.092`) | `+35 / -0` | `+24 / -0` | `+15 / -5` |
| `IFNG` Tuned (`T=0.3, M=5`) | 0.598 | **10 (`5.95×`, `p=7.51e-6`)** | 87.8% (`49`, `p=0.143`) | `+34 / -0` | `+23 / -0` | `+12 / -3` |
| **`IFNG` Tuned (`T=0.7, M=10`)** | **0.608** | **10 (`5.95×`, `p=7.51e-6`)** | 80.4% (`56`, `p=0.214`) | `+34 / -0` | `+23 / -0` | `+14 / -4` |
| `IFNG+TNF` Baseline (`T=0.7, M=2`) | 0.614 | 1 (`0.60×`, `p=8.17e-1`) | 79.7% (`64`, `p=0.219`) | `+35 / -0` | `+24 / -0` | `+15 / -6` |
| **`IFNG+TNF` Tuned (`T=0.3, M=5`)** | 0.595 | **12 (`7.14×`, `p=1.27e-7`)** | 85.4% (`48`, `p=0.167`) | **`+35 / -0`** | **`+25 / -0`** | `+13 / -4` |
| `IFNG+TNF` Tuned (`T=0.7, M=10`) | 0.599 | 7 (`4.17×`, `p=1.53e-3`) | 86.8% (`53`, `p=0.151`) | **`+35 / -0`** | **`+25 / -0`** | `+15 / -5` |
| `TRIPLE (G+A+T)` (`T=0.3, M=5`) | 0.592 | 6 (`3.57×`, `p=6.93e-3`) | 91.7% (`48`, `p=0.104`) | **`+35 / -0`** | **`+25 / -0`** | `+15 / -4` |
| `TRIPLE (G+A+T)` (`T=0.7, M=5`) | 0.595 | 6 (`3.57×`, `p=6.93e-3`) | 89.8% (`49`, `p=0.122`) | **`+35 / -0`** | `+24 / -0` | `+12 / -5` |
| `TNF` Tuned (`T=0.0, M=1` greedy) | 0.601 | 7 (`4.17×`, `p=1.53e-3`) | 15.2% (`46`, `p=1.000`) | `+2 / -28` | `+3 / -18` | `+7 / -1` |
| `TNF` Tuned (`T=0.7, M=10`) | 0.581 | 3 (`1.79×`, `p=2.37e-1`) | 58.8% (`85`, `p=1.000`) | `+25 / -10` | `+19 / -6` | `+22 / -2` |

Top-200 `MOESM4` protein hits for `IFNG+TNF T0.3 M5` (`12` proteins): `GBP1`, `GBP5`, `STAT1`, `SRGN`, `GBP4`, `TBXAS1`, `PRKAR2B`, `SQOR`, `TAP2`, `ATP6V1A`, `GPD2`, `DTX3L`.

### C. `CD3+` T-Cells Baseline (`cd3_IFNG`, `T=0.7, M=2`)

| Target | Rep `r` | ROC-AUC | Top-200 Hits (Enrich, `p`) | Raw `D_match` (`n`) | `BalAcc` | MCC | `Fisher 2×2 p` |
|---|---|---|---|---|---|---|---|
| `CD3+` RNA (`MOESM2`, `58.5%` UP) | 0.00 | 0.519 | 4 (`0.79×`, `p=0.751`) | 63.9% (`72`) | 54.2% | +0.180 | `0.292` |
| `CD3+` Proteomics (`MOESM4`, `58.1%` UP) | 0.00 | 0.524 | 0 (`0.00×`, `p=1.000`) | 83.3% (`6`) | 50.0% | +0.000 | `1.000` |

---

## 3. Key CVID Monocyte Marker Recovery (RNA-seq + Proteomics vs. Tuned Predictions)

| Marker | `MOESM2` RNA DEG (`log2FC`) | `GSE299706` RNA (`log2FC`) | `MOESM4` Prot DEP (`log2FC`) | Tuned `IFNG T0.7 M10` `[S1]` | Tuned `TRIPLE T0.3 M5` `[S1]` |
|---|---|---|---|---|---|
| `GBP1` | **+2.27** | +2.27 | **+3.85** | `+0.582` | `+0.452` |
| `GBP4` | **+1.53** | +1.53 | **+4.06** | `+0.283` | `+0.204` |
| `GBP5` | **+2.68** | +2.68 | **+4.92** | `+0.400` | `+0.432` |
| `STAT1` | **+1.24** | +1.26 | **+3.80** | `+0.305` | `+0.297` |
| `LGALS3BP` | **+1.35** | +1.35 | **+4.05** | `+0.111` | `+0.118` |
| `WARS1` | — | — | **+2.83** | `+0.194` | `+0.182` |
| `IDO1` | **+3.14** | +3.10 | — | `+0.390` | `+0.291` |
| `TAP1` | **+1.29** | +1.28 | — | `+0.280` | `+0.214` |
| `AIM2` | **+1.18** | +1.18 | — | `+0.179` | `+0.132` |
| `CXCL10` | — | **+2.14** | — | `+0.926` | `+1.000` |
| `CXCL9` | — | **+1.80** | — | `+0.643` | `+0.631` |
| `SERPING1` | — | **+1.46** | — | `+0.313` | `+0.326` |
| `TNFAIP3` | **+4.10** | +4.10 | — | `+0.092` | `+0.041` |
| `SOD2` | **+1.00** | +1.00 | — | `+0.032` | `+0.063` |

---

## 4. Summary & Scientific Interpretation

1. **Validated bidirectional RNA signal on `CD14+` monocytes:** Even accounting for the `85.2%` UP skew in `MOESM2`, tuned `IFNG` (`T=0.7, M=10`) achieves statistically significant RNA Top-200 DEG enrichment (`4.83×`, `p = 1.55e-8`, vs. baseline `1.78×, p = 0.10`) and genuine bidirectional agreement (`BalAcc = 82.8%`, `MCC = +0.533`, `Fisher p = 9.38e-5`, correctly calling `7/9` downregulated DEGs). `IFNG+TNF` (`BalAcc = 74.8%`, `p = 4.29e-3`) and `TRIPLE` (`BalAcc = 71.5%`, `p = 6.46e-3`) are also statistically significant. By contrast, `TNF` alone is **not** significant on RNA (`83.4%` raw is below the `89.9%` majority baseline; `BalAcc = 54.2%`, `Fisher p = 0.385`).
2. **Validated proteomics prioritization (with directional caveat):** Because `98.1%` (`151/154`) of `MOESM4` proteins (`FDR <= 0.20`) are upregulated, raw proteomics directional accuracy (`80–91.7%`) is confounded by base rate (`Fisher p = 0.10–0.22`). However, genome-wide prioritization across all `18,330` Parse genes is highly significant after tuning: `IFNG+TNF T0.3 M5` captures `12/154` `MOESM4` proteins in its Top-200 (`7.14×`, `p = 1.27e-7`, `AUC = 0.595`) and `IFNG T0.7 M10` captures `10/154` (`5.95×`, `p = 7.51e-6`, `AUC = 0.608`), compared with `1/154` (`0.60×`, `p = 0.82`) before tuning.
3. **Cell-type specificity and fold-change limitations:** Baseline `CD3+` T-cell `IFNG` predictions were not statistically significant on RNA (`BalAcc = 54.2%`, `Fisher p = 0.292`) or proteomics (`n = 6`, `p = 1.0`), indicating that replication is specific to `CD14+` monocytes. Additionally, within significant `CD14+` genes, rank correlation of continuous fold-change amplitudes (`DE ρ`) remains near zero — CellGemma captures *which* interferon/inflammatory genes respond and their *direction*, not quantitative patient fold-change magnitudes.
4. **Stage-1 `[S1]` vs. Stage-2 `[S2]` and sampling:** Stage-2 `[S2]` directional agreement was at chance across every run (`45–53%`, `MCC ≈ 0`, `Fisher p = 0.38–1.00`), confirming `[S1]` is needed for cross-assay bulk transfer. Greedy decoding (`T = 0.0`) degraded `TNF` proteomics directional agreement to `15.2%`.
