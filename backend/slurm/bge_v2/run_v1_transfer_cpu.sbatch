#!/bin/bash
#SBATCH --job-name=bge2_v1_transfer_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail

cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_py_3_12
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="${HORUS_BGE_V2_ROOT:?}/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"

case "${HORUS_TRANSFER_ACTION:?}" in
    prepare|aggregate)
        python -m machine_learning.bge_v2.v1_transfer \
            --run-root "$HORUS_BGE_V2_ROOT" \
            --old-results "${HORUS_OLD_RESULTS:?}" \
            "$HORUS_TRANSFER_ACTION" ;;
    smoke|task)
        seed="${HORUS_TRANSFER_SEED:-}"
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            seeds=(42 52 62)
            seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
        fi
        python -m machine_learning.bge_v2.v1_transfer \
            --run-root "$HORUS_BGE_V2_ROOT" \
            --old-results "${HORUS_OLD_RESULTS:?}" \
            --device cpu --seed "${seed:?}" \
            "$HORUS_TRANSFER_ACTION" ;;
    *) echo "Ação CPU inválida: $HORUS_TRANSFER_ACTION" >&2; exit 2 ;;
esac
