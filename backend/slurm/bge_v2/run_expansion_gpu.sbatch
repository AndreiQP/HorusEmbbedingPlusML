#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_gpu_final
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HORUS_BGE_V2_ROOT="${HORUS_BGE_V2_ROOT:?}"
export HORUS_DATASETS_ROOT="$HORUS_BGE_V2_ROOT/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"
reps=(chronological_window_4 chronological_window_5 chronological_window_6 chronological_window_7 chronological_window_8 speaker_block_4 speaker_block_5 speaker_block_6 speaker_block_7 speaker_block_8)
seeds=(42 52 62)
task="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "${HORUS_ACTION:?}" == smoke ]]; then
  python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" \
    --winner "${HORUS_WINNER_SUMMARY:?}" --shards "${HORUS_SHARDS:-16}" smoke
elif [[ "$HORUS_ACTION" == cache-train || "$HORUS_ACTION" == cache-validation ]]; then
  shards="${HORUS_SHARDS:-16}"
  shard=$((task % shards))
  split=train
  if [[ "$HORUS_ACTION" == cache-validation ]]; then
    split=validation; shards="${HORUS_VALIDATION_SHARDS:-4}"; shard=$((task % shards))
  fi
  rep="${reps[$((task / shards))]}"
  python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" \
    --representation "$rep" --split "$split" --shard "$shard" --shards "$shards" cache-shard
elif [[ "$HORUS_ACTION" == train ]]; then
  rep_index=$((task / 3))
  if (( rep_index == 0 )); then rep=canonical_message; else rep="${reps[$((rep_index - 1))]}"; fi
  python -m machine_learning.bge_v2.expansion_study --run-root "$HORUS_BGE_V2_ROOT" \
    --winner "${HORUS_WINNER_SUMMARY:?}" --representation "$rep" \
    --seed "${seeds[$((task % 3))]}" train
else
  echo "HORUS_ACTION inválida" >&2; exit 2
fi
