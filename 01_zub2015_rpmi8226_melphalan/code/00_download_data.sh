#!/usr/bin/env bash
# Download all raw public data for Study 01: Zub et al. (2015) PLoS ONE 10.1371/journal.pone.0119857
# Usage (from inside 01_zub2015_rpmi8226_melphalan/):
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
    curl -fSL --retry 3 --retry-delay 2 -o "${dest}.tmp" "${url}"
    mv "${dest}.tmp" "${dest}"
    echo "[ok] $2 ($(du -h "${dest}" | cut -f1))"
}

# 1. GEO GSE60970 transcriptome (Illumina HumanHT-12 v3, 24 samples: RPMI8226 & LR5 +/- melphalan)
fetch "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE60nnn/GSE60970/matrix/GSE60970_series_matrix.txt.gz" \
      "GSE60970_series_matrix.txt.gz"

# 2. GEO GPL6947 probe-to-gene annotation table
fetch "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6947/annot/GPL6947.annot.gz" \
      "GPL6947.annot.gz"

# 3. PLoS ONE S1 Table (MaxQuant SILAC proteome, LR5 Heavy / RPMI8226 Light; PRIDE PXD001276)
fetch "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0119857.s001" \
      "S1_Table.txt"

# 4. PLoS ONE S2 Table (Published Illumina DEG table: LrC-C and LrT-T)
fetch "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0119857.s002" \
      "S2_Table.csv"

# 5. PubChem compound metadata & SMILES for Melphalan
fetch "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/melphalan/property/CanonicalSMILES,IsomericSMILES,MolecularFormula,MolecularWeight/JSON" \
      "melphalan_pubchem.json"

echo "All raw data for Study 01 ready in ${RAW_DIR}."
