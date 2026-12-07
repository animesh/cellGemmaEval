#!/usr/bin/env bash
# Download all raw public data for Study 02: Iveland et al. (2025) Sci. Rep. 10.1038/s41598-025-86007-w
# Usage (from inside 02_iveland2025_a549_pemetrexed_entinostat/):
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

# 1. Scientific Reports supplementary tables (MOESM5 + MOESM6 LFQ proteome of 6,208 proteins)
fetch "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-025-86007-w/MediaObjects/41598_2025_86007_MOESM5_ESM.xlsx" \
      "MOESM5.xlsx"
fetch "https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-025-86007-w/MediaObjects/41598_2025_86007_MOESM6_ESM.xlsx" \
      "MOESM6.xlsx"

# 2. PubChem compound metadata & SMILES for Pemetrexed (PMX) and Entinostat (MS-275)
fetch "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/pemetrexed/property/CanonicalSMILES,IsomericSMILES,MolecularFormula,MolecularWeight/JSON" \
      "pemetrexed.json"
fetch "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/entinostat/property/CanonicalSMILES,IsomericSMILES,MolecularFormula,MolecularWeight/JSON" \
      "entinostat.json"

# 3. Open-access article HTML for provenance & citation metadata
fetch "https://www.nature.com/articles/s41598-025-86007-w" \
      "article.html"

# 4. Tahoe-100M metadata & real A549 (CVCL_0023) DMSO control cells from Hugging Face
fetch "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/gene_metadata.parquet" \
      "gene_metadata.parquet"
fetch "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/sample_metadata.parquet" \
      "sample_metadata.parquet"

A549_PQ="${RAW_DIR}/tahoe_a549_dmso_cells.parquet"
if [[ -s "${A549_PQ}" && "${FORCE}" != "1" ]]; then
    echo "[skip] tahoe_a549_dmso_cells.parquet already exists ($(du -h "${A549_PQ}" | cut -f1))"
else
    SHARD_TMP="${RAW_DIR}/train-00241-of-03388.parquet.tmp"
    echo "[download] Tahoe-100M shard 00241 -> filtering CVCL_0023 (A549) DMSO_TF control cells..."
    curl -fSL --retry 3 --retry-delay 2 -o "${SHARD_TMP}" \
        "https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/data/train-00241-of-03388.parquet"
    python3 - "${SHARD_TMP}" "${A549_PQ}" <<'PY'
import sys
import pyarrow.compute as pc
import pyarrow.parquet as pq

src, dst = sys.argv[1], sys.argv[2]
tbl = pq.read_table(src, columns=["genes", "expressions", "drug", "sample", "cell_line_id"])
mask = pc.and_(
    pc.equal(tbl["cell_line_id"], "CVCL_0023"),
    pc.equal(tbl["drug"], "DMSO_TF"),
)
sub = tbl.filter(mask)
pq.write_table(sub, dst)
print(f"[ok] Extracted {sub.num_rows} A549 (CVCL_0023) DMSO_TF cells -> {dst}")
PY
    rm -f "${SHARD_TMP}"
fi

echo "All raw data for Study 02 ready in ${RAW_DIR}."
