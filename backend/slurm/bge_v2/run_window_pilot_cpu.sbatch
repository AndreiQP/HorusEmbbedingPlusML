#!/bin/bash
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_py_3_12
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="${HORUS_BGE_V2_ROOT:?}/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"

case "${HORUS_PILOT_ACTION:?}" in
    prepare|prepare-micro|collect|compare-full)
        python -m machine_learning.bge_v2.window_pilot --run-root "$HORUS_BGE_V2_ROOT" "$HORUS_PILOT_ACTION" --shards "${HORUS_PILOT_SHARDS:-8}" ;;
    *) echo "Ação CPU inválida: $HORUS_PILOT_ACTION" >&2; exit 2 ;;
esac
