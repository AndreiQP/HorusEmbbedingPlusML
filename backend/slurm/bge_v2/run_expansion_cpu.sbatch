#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_py_3_12
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_BGE_V2_ROOT="${HORUS_BGE_V2_ROOT:?}"
export HORUS_DATASETS_ROOT="$HORUS_BGE_V2_ROOT/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"
reps=(canonical_message chronological_window_4 chronological_window_5 chronological_window_6 chronological_window_7 chronological_window_8 speaker_block_4 speaker_block_5 speaker_block_6 speaker_block_7 speaker_block_8)
task="${SLURM_ARRAY_TASK_ID:-0}"
case "${HORUS_ACTION:?}" in
  prepare)
    python -m machine_learning.bge_v2.dataset --source-root "${HORUS_SOURCE_ROOT:?}" \
      --run-root "$HORUS_BGE_V2_ROOT" --expected-train-count 51913 ;;
  canonical-train|canonical-validation)
    shards="${HORUS_SHARDS:-16}"
    split=train
    if [[ "$HORUS_ACTION" == canonical-validation ]]; then
      split=validation; shards="${HORUS_VALIDATION_SHARDS:-4}"
    fi
    python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" \
      --representation canonical_message --split "$split" --shard "$((task % shards))" \
      --shards "$shards" cache-shard ;;
  collect-cache)
    split=train; if (( task % 2 )); then split=validation; fi
    shards="${HORUS_SHARDS:-16}"
    if [[ "$split" == validation ]]; then shards="${HORUS_VALIDATION_SHARDS:-4}"; fi
    python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" \
      --representation "${reps[$((task / 2))]}" --split "$split" \
      --shards "$shards" collect-cache ;;
  collect-metrics)
    python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" collect-metrics ;;
  *) echo "HORUS_ACTION inválida" >&2; exit 2 ;;
esac
