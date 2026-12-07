# CellGemma (`google/cellgemma-e4b`) Multi-Omics Replication Suite

Evaluation of Google DeepMind's **CellGemma (`google/cellgemma-e4b`)** perturbation model across three published transcriptomic and proteomic studies from NTNU / St. Olavs Hospital / Oslo University Hospital.

## Directory Layout

| Folder | Study | System & Perturbation | Ground Truth Data | Statistically Validated Findings |
|---|---|---|---|---|
| [`01_zub2015_rpmi8226_melphalan/`](./01_zub2015_rpmi8226_melphalan/) | Zub et al. (*PLoS ONE*, 2015) · [10.1371/journal.pone.0119857](https://doi.org/10.1371/journal.pone.0119857) | `RPMI8226` / `LR5` multiple myeloma + Melphalan (`5 / 50 µM`, `tahoe` & `l1000` decoders) | `GSE60970` microarray (`S2_Table.csv`) + `PXD001276` SILAC proteome (`S1_Table.txt`) | Out-of-distribution (`RPMI8226` & Melphalan absent from training). Stage-1 `[S1]` is anti-correlated with 6 h acute mRNA (`39.8%`, `p = 4.5e-11`), shows modest positive agreement with balanced chronic SILAC proteome at `5 µM` (`61.1%`, `BalAcc = 61.1%`, `MCC = +0.223`, `Fisher p = 2.4e-3`), and misses key resistance markers (`AKR1C2/3`, Warburg, `IL8`/`VEGF`). |
| [`02_iveland2025_a549_pemetrexed_entinostat/`](./02_iveland2025_a549_pemetrexed_entinostat/) | Iveland et al. (*Sci. Rep.*, 2025) · [10.1038/s41598-025-86007-w](https://doi.org/10.1038/s41598-025-86007-w) | `A549` (`CVCL_0023`) NSCLC + Pemetrexed (`0.5 µM`), Entinostat (`MS-275`, `5 µM`), Combo (`tahoe` decoder) | `MOESM6.xlsx` LFQ proteome (`6,208` proteins; `51.6%` UP for `PMX`) + Tahoe-100M `A549` DMSO baseline (`36` cells) | In-distribution `PMX`: tuning makes `[S1]` statistically significant (`D_match = 75.9%`, `BalAcc = 69.4%`, `MCC = +0.429`, `Fisher p = 4.97e-3`; `multicell10` Top-200 `1.59×`, `p = 5.8e-3`). `MS-275` (`Fisher p >= 0.052`) and sequential `Combo` (`MCC = -0.244`) are not significantly replicated. |
| [`03_yang2026_cvid_monocytes_tcells/`](./03_yang2026_cvid_monocytes_tcells/) | Yang et al. (*J. Clin. Immunol.*, 2026) · [10.1007/s10875-026-02016-y](https://doi.org/10.1007/s10875-026-02016-y) | `CVID` `CD14+` monocytes & `CD3+` T-cells simulated with `IFN-γ`, `IFN-α2`, `TNF`, cocktails (`parse` decoder) | `GSE299706` RNA-seq + `MOESM2` DEGs (`85.2%` UP) + `MOESM4` proteomics DEPs (`FDR <= 0.20`, `98.1%` UP, `n = 154`) | Closest agreement among the three studies on `CD14+` monocytes: tuned `IFNG` achieves significant RNA Top-200 enrichment (`4.83×`, `p = 1.55e-8`) and bidirectional agreement (`BalAcc = 82.8%`, `MCC = +0.533`, `Fisher p = 9.38e-5`), plus genome-wide proteomics Top-200 enrichment (`IFNG+TNF`: `7.14×`, `p = 1.27e-7`; `IFNG`: `5.95×`, `p = 7.51e-6`). `MOESM4` directional match (`80–91.7%`) is confounded by `98.1%` UP skew (`Fisher p > 0.10`). `TNF` alone (`Fisher p = 0.39`) and `CD3+` T-cells (`Fisher p = 0.29`) are not significant. |

Each folder contains its own `README.md`, `RESULTS.md`, `code/` (including `00_download_data.sh` and `cellgemmaRun.py`), `data/raw/`, `data/prepared/`, and `results/`.

## Summary Figures

Generated from the evaluated outputs using [`figures/generate_substack_figures.py`](./figures/generate_substack_figures.py):

![Study 1: CellGemma vs. Zub et al. (2015)](./figures/fig1_zub2015_melphalan_evaluation.png)

![Across All Three Studies: Out-of-Distribution Failure to In-Distribution Signal](./figures/fig2_cross_paper_correspondence.png)

```bash
module load matplotlib/3.9.2-gfbf-2024a
python3 figures/generate_substack_figures.py
```

## Shared HPC Environment Setup (Sigma2 Saga / Apptainer)

### 1. Build the Apptainer Container (`environment/cellgemma.def`)

```bash
PROJECT_DIR="/cluster/projects/nn9036k"
apptainer build \
    --build-arg "PIP_CERT_PATH=${SSL_CERT_FILE:-}" \
    "${PROJECT_DIR}/cellgemma.sif" \
    environment/cellgemma.def
```

The container provides Python 3.12, PyTorch (`cu132`), `transformers 5.25`, `accelerate`, `safetensors`, `huggingface_hub`, and `numpy`.

### 2. Pre-Cache `google/cellgemma-e4b` for Offline GPU Compute Nodes

Sigma2 Saga compute nodes have no outbound internet access. Download the model snapshot once on a login node:

```bash
export HF_HOME="/cluster/projects/nn9036k/.cache/huggingface"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('google/cellgemma-e4b')"
```

### 3. Methodological Takeaways Across All Three Studies

* Pass `use_kernels=False` to `AutoModelForCausalLM.from_pretrained(...)` when running offline with `transformers 5.25` (avoids missing `kernels-community/activation` Hub lookup).
* For cross-assay transfer to bulk RNA-seq or MS proteomics, score with **Stage-1 signed reciprocal-rank (`[S1]`)** rather than the scRNA-seq Stage-2 `ExpressionDecoder` (`[S2]`). Across both Study 02 (`PMX`) and Study 03 (`CD14+` RNA), `[S2]` directional accuracy was statistically indistinguishable from chance (`MCC ≈ 0`, `Fisher p >= 0.34`), whereas `[S1]` yielded statistically significant bidirectional agreement.
* Always evaluate directional accuracy alongside **class balance, Balanced Accuracy, MCC, and Fisher's exact `2×2` test** — raw directional match (`D_match`) can be misleading when ground-truth DEGs/DEPs are heavily skewed toward one direction (e.g., `85.2%` UP in `MOESM2` RNA and `98.1%` UP in `MOESM4` proteomics).
* Recommended inference settings on A100 GPUs: **`T = 0.7, M = 10`** or **`T = 0.3, M = 5`** using batched `num_return_sequences=5` and `max_new_tokens=4096`. Avoid greedy (`T = 0.0`) on heterogeneous perturbations such as `TNF`.
