#!/bin/bash
#SBATCH --account=nn9036k
#SBATCH --job-name=cg_iveland_tune
#SBATCH --partition=a100
#SBATCH --gpus=1
#SBATCH --qos=devel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=02:00:00
#SBATCH --mail-user=animesh.sharma@ntnu.no
#SBATCH --mail-type=ALL
#SBATCH --output=results/logs/cg_tune_%j.out
#SBATCH --error=results/logs/cg_tune_%j.err

# Run from inside 02_iveland2025_a549_pemetrexed_entinostat/:
#   sbatch code/03_run_tuned_sweep.sh

set -euo pipefail
PAPER_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROJECT_DIR="${PROJECT_DIR:-/cluster/projects/nn9036k}"
SIF_IMAGE="${SIF_IMAGE:-${PROJECT_DIR}/cellgemma.sif}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${PROJECT_DIR}/.cache/huggingface}"

mkdir -p "${PAPER_DIR}/results/logs"

apptainer exec --nv --cleanenv \
    --env HF_HOME="${HF_CACHE_DIR}" \
    --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 \
    --env PYTHONUNBUFFERED=1 \
    --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
    "${SIF_IMAGE}" \
    python3 "${PAPER_DIR}/code/03_run_tuned_sweep.py"
