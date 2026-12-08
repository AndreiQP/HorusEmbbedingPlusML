#!/bin/bash
#SBATCH --job-name=bge2_dl01_smoke
#SBATCH --partition=l40s
#SBATCH --nodelist=dl-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail

cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_gpu_final
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="${HORUS_BGE_V2_ROOT:?}/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python -m machine_learning.bge_v2.dl01_smoke --run-root "$HORUS_BGE_V2_ROOT"
