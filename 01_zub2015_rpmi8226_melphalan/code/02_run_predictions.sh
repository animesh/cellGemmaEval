#!/bin/bash
#SBATCH --account=nn9036k
#SBATCH --job-name=cg_zub2015
#SBATCH --partition=a100
#SBATCH --gpus=1
#SBATCH --qos=devel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=02:00:00
#SBATCH --mail-user=animesh.sharma@ntnu.no
#SBATCH --mail-type=ALL
#SBATCH --output=results/logs/cg_zub2015_%j.out
#SBATCH --error=results/logs/cg_zub2015_%j.err

# Run from inside 01_zub2015_rpmi8226_melphalan/:
#   sbatch code/02_run_predictions.sh

set -euo pipefail
PAPER_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROJECT_DIR="${PROJECT_DIR:-/cluster/projects/nn9036k}"
SIF_IMAGE="${SIF_IMAGE:-${PROJECT_DIR}/cellgemma.sif}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${PROJECT_DIR}/.cache/huggingface}"

mkdir -p "${PAPER_DIR}/results/logs"

apptainer exec \
    --nv \
    --cleanenv \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONUNBUFFERED=1 \
    --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
    "${SIF_IMAGE}" \
    python3 "${PAPER_DIR}/code/02_run_predictions.py"
