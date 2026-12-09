#!/bin/bash
#SBATCH --job-name=bge2_v1_transfer_gpu
#SBATCH --partition=l40s
#SBATCH --exclude=dl-01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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

seed="${HORUS_TRANSFER_SEED:-}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    seeds=(42 52 62)
    seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
fi

case "${HORUS_TRANSFER_ACTION:?}" in
    smoke|task)
        python -m machine_learning.bge_v2.v1_transfer \
            --run-root "$HORUS_BGE_V2_ROOT" \
            --old-results "${HORUS_OLD_RESULTS:?}" \
            --device cuda --seed "${seed:?}" \
            "$HORUS_TRANSFER_ACTION" ;;
    *) echo "Ação GPU inválida: $HORUS_TRANSFER_ACTION" >&2; exit 2 ;;
esac
