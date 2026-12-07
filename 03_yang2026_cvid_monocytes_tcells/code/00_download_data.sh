#!/usr/bin/env bash
# Download all raw public data for Study 03: Yang et al. (2026) J. Clin. Immunol. 10.1007/s10875-026-02016-y
# Usage (from inside 03_yang2026_cvid_monocytes_tcells/):
#   bash code/00_download_data.sh
# Set FORCE=1 to re-download files that already exist in data/raw/.

set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${PAPER_DIR}/data/raw"
mkdir -p "${RAW_DIR}"
FORCE="${FORCE:-0}"

fetch() {
    local url="$1"
    local dest="${RAW_DIR}/$2"
    if [[ -s "${dest}" && "${FORCE}" != "1" ]]; then
        echo "[skip] $2 already exists ($(du -h "${dest}" | cut -f1))"
        return 0
    fi
    echo "[download] $2 <- ${url}"
    curl -fSL --retry 3 --retry-delay 2 -A "Mozilla/5.0" -o "${dest}.tmp" "${url}"
    mv "${dest}.tmp" "${dest}"
    echo "[ok] $2 ($(du -h "${dest}" | cut -f1))"
}

# 1. GEO GSE299706 bulk RNA-seq normalized count matrix & series metadata (20 samples: CD3+ & CD14+ CVID vs healthy)
fetch "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE299nnn/GSE299706/suppl/GSE299706_normalized_count.txt.gz" \
      "GSE299706_normalized_count.txt.gz"
fetch "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE299nnn/GSE299706/matrix/GSE299706_series_matrix.txt.gz" \
      "GSE299706_series_matrix.txt.gz"

# 2. Springer Nature supplementary tables (DESeq2 DEGs, pathway analysis, proteomics DEPs)
fetch "https://static-content.springer.com/esm/art%3A10.1007%2Fs10875-026-02016-y/MediaObjects/10875_2026_2016_MOESM2_ESM.xlsx" \
      "MOESM2.xlsx"
fetch "https://static-content.springer.com/esm/art%3A10.1007%2Fs10875-026-02016-y/MediaObjects/10875_2026_2016_MOESM3_ESM.xlsx" \
      "MOESM3.xlsx"
fetch "https://static-content.springer.com/esm/art%3A10.1007%2Fs10875-026-02016-y/MediaObjects/10875_2026_2016_MOESM4_ESM.xlsx" \
      "MOESM4.xlsx"

# 3. Open-access article HTML for provenance & citation metadata
fetch "https://link.springer.com/article/10.1007/s10875-026-02016-y" \
      "article.html"

echo "All raw data for Study 03 ready in ${RAW_DIR}."
