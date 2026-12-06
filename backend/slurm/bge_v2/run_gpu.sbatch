#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

PROJECT_ROOT="${HORUS_PROJECT_ROOT:?}"
RUN_ROOT="${HORUS_BGE_V2_ROOT:?}"
ACTION="${HORUS_ACTION:?}"
SHARDS="${HORUS_SHARDS:-32}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
cd "$PROJECT_ROOT"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_gpu_final
export PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="$RUN_ROOT/datasets"
export HORUS_EXPERIMENT_ROOT="$RUN_ROOT/results"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CHECKPOINT_ROOT="$HORUS_EXPERIMENT_ROOT/transformer"
HIER_ROOT="$HORUS_EXPERIMENT_ROOT/transformer/studies/hierarchical_explainability"
CONTEXT_ROOT="$HIER_ROOT/context_blocks"

python - <<'PY'
import os
import socket
import subprocess
import torch

print(f"[gpu-preflight] node={socket.gethostname()} visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
subprocess.run([
    "nvidia-smi", "--query-gpu=index,uuid,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total",
    "--format=csv,noheader",
], check=False)
assert torch.cuda.is_available(), "CUDA indisponível"
print(f"[gpu-preflight] device={torch.cuda.get_device_name()}", flush=True)
probe = torch.ones((512, 512), device="cuda")
_ = (probe @ probe).sum().item()
torch.cuda.synchronize()
print("[gpu-preflight] allocation and matrix multiplication passed", flush=True)
PY
REPRESENTATIONS=(canonical_message speaker_block_4 chronological_window_4 chronological_window_5 chronological_window_6 chronological_window_7 chronological_window_8)
MODES=(frozen_probe retrained)
SPLITS=(test_internal validation)
SEEDS=(42 52 62)

case "$ACTION" in
    source-ablation-smoke)
        python -m machine_learning.bge_v2.source_ablation --run-root "$RUN_ROOT" smoke ;;
    source-ablation-task)
        python -m machine_learning.bge_v2.source_ablation --run-root "$RUN_ROOT" task --index "$TASK" ;;
    search)
        python -m machine_learning.bge_v2.pipeline --run-root "$RUN_ROOT" search-task \
            --stage "${HORUS_STAGE:?}" --index "$TASK" ;;
    finalist)
        python -m machine_learning.bge_v2.pipeline --run-root "$RUN_ROOT" finalist-task \
            --seed "${SEEDS[$TASK]}" ;;
    heads)
        split="${SPLITS[$((TASK % 2))]}"
        seed="${SEEDS[$((TASK / 2))]}"
        python -m machine_learning.studies explainability --embedding bge \
            --seed "$seed" --split "$split" ;;
    hierarchical|saturation)
        split="${SPLITS[$((TASK / SHARDS))]}"
        shard="$((TASK % SHARDS))"
        action=shard
        [[ "$ACTION" == saturation ]] && action=saturation-shard
        python -m machine_learning.studies hierarchical-study --action "$action" \
            --split "$split" --shard-index "$shard" --shard-count "$SHARDS" \
            --checkpoint-root "$CHECKPOINT_ROOT" --output-dir "$HIER_ROOT" --device cuda ;;
    context-cache)
        representation="${REPRESENTATIONS[$((TASK / 2))]}"
        source_splits=(train validation)
        python -m machine_learning.studies context-block-study --action cache \
            --representation "$representation" --source-split "${source_splits[$((TASK % 2))]}" \
            --output-dir "$CONTEXT_ROOT" --device cuda ;;
    context-train)
        representation="${REPRESENTATIONS[$((TASK / 3 + 1))]}"
        python -m machine_learning.studies context-block-study --action train \
            --representation "$representation" --seed "${SEEDS[$((TASK % 3))]}" \
            --output-dir "$CONTEXT_ROOT" --device cuda ;;
    context-explain)
        shard="$((TASK % SHARDS))"
        combination="$((TASK / SHARDS))"
        split="${SPLITS[$((combination % 2))]}"
        combination="$((combination / 2))"
        mode="${MODES[$((combination % 2))]}"
        representation="${REPRESENTATIONS[$((combination / 2))]}"
        python -m machine_learning.studies context-block-study --action explain \
            --representation "$representation" --model-mode "$mode" --split "$split" \
            --shard-index "$shard" --shard-count "$SHARDS" \
            --checkpoint-root "$CHECKPOINT_ROOT" --output-dir "$CONTEXT_ROOT" --device cuda ;;
    smoke)
        python -m machine_learning.bge_v2.smoke --run-root "$RUN_ROOT" ;;
    *) echo "Ação GPU inválida: $ACTION" >&2; exit 2 ;;
esac
