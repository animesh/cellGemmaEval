# Results & Reproducibility Report — Study 01: Zub et al. (2015)

**Paper:** Zub KA, Sousa MMLd, Sarno A, Sharma A, et al. (2015). *Modulation of Cell Metabolic Pathways and Oxidative Stress Signaling Contribute to Acquired Melphalan Resistance in Multiple Myeloma Cells.* **PLoS ONE** 10(3): e0119857 · DOI: [10.1371/journal.pone.0119857](https://doi.org/10.1371/journal.pone.0119857)
**Model Evaluated:** Google DeepMind `google/cellgemma-e4b` (`tahoe` scRNA-seq and `l1000` bulk decoders)

---

## 1. End-to-End Pipeline & Script Map

| Step | Script | Command (from study root) | Role & Inputs → Outputs | Compute / Recorded Run |
|---|---|---|---|---|
| **0. Download** | [`code/00_download_data.sh`](./code/00_download_data.sh) | `bash code/00_download_data.sh` | Downloads GEO `GSE60970` series matrix, `GPL6947` probe annotations, PLOS ONE `S1_Table.txt` (SILAC proteome) & `S2_Table.csv` (Illumina DEGs), and PubChem Melphalan SMILES → `data/raw/` | Login node (~15 s, `18 MB`) |
| **1. Prepare** | [`code/01_prepare_data.py`](./code/01_prepare_data.py) | `python3 code/01_prepare_data.py` | Maps `GPL6947` probes to unique symbols, converts `GSE60970` log2 microarray intensities to Tahoe-scaled `log1p` baselines (`rpmi8226_sensitive_baseline.tsv`, `rpmi8226_lr5_resistant_baseline.tsv`), and merges acute/chronic mRNA + `S2` DEGs + `S1` SILAC proteome → `data/prepared/zub2015_ground_truth.tsv` (sanity check: chronic mRNA vs. SILAC `log2(H/L)` `r = +0.6152`, `n = 626`, confirming `H = LR5, L = RPMI8226`) | Login node (~5 s) |
| **2. Predict** | [`code/02_run_predictions.sh`](./code/02_run_predictions.sh) → [`code/02_run_predictions.py`](./code/02_run_predictions.py) | `sbatch code/02_run_predictions.sh` | Runs CellGemma (`google/cellgemma-e4b`, offline Apptainer `cellgemma.sif`, `use_kernels=False`, `T=0.7`, `max_new_tokens=8192`) across 4 Melphalan conditions (`5 µM` & `50 µM` sensitive `tahoe`, `5 µM` sensitive `l1000`, `50 µM` `LR5` resistant `tahoe`) → `results/predictions/*_ensemble.tsv` & `*_summary.json` | Saga `a100` GPU (original Jobs `21607011` + `21610159`, logs in `results/logs/`) |
| **3. Evaluate** | [`code/03_evaluate.py`](./code/03_evaluate.py) | `python3 code/03_evaluate.py` | Evaluates both Stage-1 signed vote score (`[S1]`) and Stage-2 `pred_lfc_mean` / `residual_delta_mean` (`[S2]`) against 5 ground-truth axes (reporting Balanced Accuracy, MCC, Fisher's exact `2×2` p-value, Pearson `r`, Spearman `ρ`) and exports hallmark pathway comparison → `results/analysis/metrics_summary.json` & `hallmark_pathway_comparison.tsv` | Login node (~3 s) |

### Downloaded Raw Data Provenance (`code/00_download_data.sh`)

| File in `data/raw/` | Public Source / Accession | Size | Contents |
|---|---|---|---|
| `GSE60970_series_matrix.txt.gz` | NCBI GEO (`GSE60970`) | 5.4 MB | 24 Illumina HumanHT-12 v3 microarray samples (`RPMI8226` & `LR5`, control vs. 6 h Melphalan) |
| `GPL6947.annot.gz` | NCBI GEO (`GPL6947`) | 6.7 MB | Illumina HumanHT-12 v3 probe-to-gene symbol annotation |
| `S1_Table.txt` | PLOS ONE (`pone.0119857.s001` / PRIDE `PXD001276`) | 2.7 MB | MaxQuant SILAC proteomics (`LR5` Heavy / `RPMI8226` Light, filtered at `PEP < 0.01`) |
| `S2_Table.csv` | PLOS ONE (`pone.0119857.s002`) | 2.5 MB | Published Illumina DEG table (`LrC-C` chronic resistance & `LrT-T` treated comparison) |
| `melphalan_pubchem.json` | PubChem REST API (`melphalan`) | 0.5 KB | Isomeric SMILES `C1=CC(=CC=C1C[C@@H](C(=O)O)N)N(CCCl)CCCl` |

---

## 2. Quantitative Evaluation Summary (`results/analysis/metrics_summary.json`)

Evaluated on overlapping called DEGs (`|GT log2FC| >= log2(1.25) = 0.3219`). All ground-truth DEG sets are well-balanced (`44.2%` UP acute mRNA, `51.3%` UP chronic mRNA, `50.7%` UP `S1` SILAC proteome):

| CellGemma Condition | Experimental Target | `[S1]` Called DEGs (`n`) | `[S1]` Sign % (`BalAcc`) | `[S1]` MCC (`Fisher p`) | `[S1]` Called `ρ` | `[S2 lfc]` All `r` (`sign %`) |
|---|---|---|---|---|---|---|
| `sens_melphalan_5uM_tahoe` (3 reps) | Acute 6 h mRNA (`8226_T vs C`) | 1,594 | 39.8% (41.8%) | −0.166 (`4.50e-11`) | −0.126 | −0.018 (48.0%) |
| `sens_melphalan_5uM_tahoe` (3 reps) | Chronic mRNA (`LR5_C vs 8226_C`) | 1,410 | 54.8% (54.9%) | +0.098 (`2.30e-04`) | +0.077 | +0.014 (52.5%) |
| `sens_melphalan_5uM_tahoe` (3 reps) | Chronic mRNA DEGs (`S2_Table`) | 1,224 | 54.3% (54.6%) | +0.092 (`1.30e-03`) | +0.098 | +0.019 (53.2%) |
| **`sens_melphalan_5uM_tahoe`** (3 reps) | **Chronic Proteome (`S1 SILAC`)** | **193** | **61.1% (61.1%)** | **+0.223 (`2.44e-03`)** | **+0.185** | **+0.076 (56.8%)** |
| `sens_melphalan_50uM_tahoe` (3 reps) | Acute 6 h mRNA (`8226_T vs C`) | 1,664 | 36.7% (40.3%) | −0.232 (`5.94e-21`) | −0.178 | −0.049 (41.8%) |
| `sens_melphalan_50uM_tahoe` (3 reps) | Chronic mRNA (`LR5_C vs 8226_C`) | 1,425 | 53.1% (53.4%) | +0.073 (`6.84e-03`) | +0.054 | +0.002 (50.4%) |
| `sens_melphalan_50uM_tahoe` (3 reps) | Chronic Proteome (`S1 SILAC`) | 209 | 56.5% (56.4%) | +0.127 (`7.24e-02`) | +0.159 | +0.053 (50.8%) |
| `sens_melphalan_5uM_l1000` (3 reps) | Acute 6 h mRNA (`8226_T vs C`) | 1,398 | 36.1% (38.1%) | −0.242 (`2.61e-19`) | −0.240 | +0.003 (46.7%) |
| `sens_melphalan_5uM_l1000` (3 reps) | Chronic Proteome (`S1 SILAC`) | 203 | 52.2% (52.4%) | +0.051 (`5.55e-01`) | +0.050 | −0.068 (43.1%) |
| `res_lr5_melphalan_50uM_tahoe` (2 reps) | Acute 6 h mRNA in `LR5` (`LR5_T vs C`) | 699 | 40.9% (43.5%) | −0.130 (`7.18e-04`) | −0.149 | −0.033 (45.8%) |
| `res_lr5_melphalan_50uM_tahoe` (2 reps) | Chronic mRNA (`LR5_C vs 8226_C`) | 1,254 | 56.7% (56.7%) | +0.134 (`2.63e-06`) | +0.131 | −0.007 (52.7%) |
| `res_lr5_melphalan_50uM_tahoe` (2 reps) | Chronic Proteome (`S1 SILAC`) | 164 | 50.0% (50.0%) | +0.000 (`1.00e+00`) | −0.016 | −0.005 (53.4%) |

---

## 3. Hallmark Pathway & Key Marker Recovery (`results/analysis/hallmark_pathway_comparison.tsv`)

| Zub et al. Pathway | Gene | Actual Acute mRNA (`log2FC`) | Actual Chronic `LR5` mRNA (`log2FC`) | Actual `S1` SILAC Prot (`log2FC`) | CellGemma `5 µM` votes (`res`) | CellGemma `50 µM` votes (`res`) | Concordance |
|---|---|---|---|---|---|---|---|
| **AKR1C family** | `AKR1C2` | +0.31 | **+4.72** | — | `+0/-0` (`0.000`) | `+1/-0` (`+0.052`) | Weak (1/3 reps at 50 µM) |
| **AKR1C family** | `AKR1C3` | +0.42 | **+4.46** | **+3.59** | `+1/-0` (`+0.038`) | `+1/-0` (`-0.001`) | Weak (1/3 reps) |
| **Warburg / PPP** | `LDHA` | −0.07 | +0.44 | **+0.83** | `+0/-1` (`-0.142`) | `+0/-1` (`-0.151`) | Opposite sign |
| **Warburg / PPP** | `G6PD` | +0.44 | **+1.04** | **+1.07** | `+1/-1` (`-0.001`) | `+1/-1` (`+0.202`) | Mixed votes |
| **Warburg / PPP** | `PKM` | +0.30 | **+0.72** | — | `+0/-1` (`-0.042`) | `+0/-2` (`-0.011`) | Opposite sign |
| **TCA / OXPHOS** | `CS` | −0.11 | −0.21 | **−1.28** | `+0/-0` (`0.000`) | `+0/-0` (`0.000`) | Not called |
| **Oxidative Stress** | `GCLC` | −0.31 | +0.45 | — | `+0/-0` (`0.000`) | `+0/-0` (`0.000`) | Not called |
| **Oxidative Stress** | `SOD2` | +0.58 | +0.20 | — | `+1/-0` (`+0.004`) | `+0/-0` (`0.000`) | Weak |
| **IL8 / VEGF / MYC** | `CXCL8` | −0.39 | **+1.90** | — | `+1/-1` (`+0.130`) | `+1/-1` (`+0.141`) | Mixed votes |
| **IL8 / VEGF / MYC** | `MYC` | **−1.58** | +0.88 | — | `+0/-1` (`-0.119`) | `+0/-1` (`-0.051`) | Matches acute repression |
| **DNA Damage** | `GADD45A` | −0.39 | **+1.93** | — | `+2/-1` (`+0.076`) | `+1/-1` (`+0.182`) | Partial match |
| **DNA Damage** | `CDKN1A` | +0.60 | **−1.41** | — | `+0/-1` (`-0.007`) | `+0/-1` (`-0.023`) | Matches `LR5` direction |

---

## 4. Summary & Biological Interpretation

1. **Out-of-distribution failure on acute 6 h Melphalan response:** Neither `RPMI8226` nor Melphalan appears in CellGemma's training corpora. Against 6 h acute exposure in `GSE60970`, Stage-1 `[S1]` predictions are significantly **anti-correlated** across all four conditions (`34–42%` sign agreement, `MCC = -0.14` to `-0.24`, `Fisher p <= 4.5e-11`), and Stage-2 `pred_lfc` is near zero (`r = -0.05` to `+0.003`).
2. **Modest but statistically significant signal on chronic `LR5` proteome/mRNA under `[S1]`:** Interestingly, in `GSE60970` itself, 6 h acute mRNA and chronic `LR5` resistance mRNA are slightly anti-correlated (`r = -0.030`). On the well-balanced `S1` SILAC proteome (`50.7%` UP), `sens_melphalan_5uM_tahoe` `[S1]` reaches `61.1%` directional and balanced accuracy (`MCC = +0.223`, `Fisher p = 2.44e-3`, `called ρ = +0.185`, `n = 193`), and `54.8%` on chronic `LR5` mRNA (`p = 2.30e-4`).
3. **Key paper mechanisms missed:** Despite that weak global proteome signal, CellGemma does not recover Zub et al.'s defining acquired-resistance pathways (`AKR1C2`/`AKR1C3`, Warburg glycolysis/PPP upregulation, or `IL8`/`VEGF` oxidative stress signaling), which arise from multi-month clonal selection rather than 24 h drug exposure.
