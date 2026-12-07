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

cd "${HORUS_PROJECT_ROOT:?}"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_gpu_final
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="${HORUS_BGE_V2_ROOT:?}/datasets"
export HORUS_EXPERIMENT_ROOT="$HORUS_BGE_V2_ROOT/results"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python - <<'PY'
import torch
assert torch.cuda.is_available(), "GPU não disponível"
print(f"[pilot] GPU: {torch.cuda.get_device_name()}", flush=True)
PY

case "${HORUS_PILOT_ACTION:?}" in
    smoke)
        python -m machine_learning.bge_v2.window_pilot --run-root "$HORUS_BGE_V2_ROOT" smoke ;;
    cache)
        python -m machine_learning.bge_v2.window_pilot --run-root "$HORUS_BGE_V2_ROOT" cache --index "${SLURM_ARRAY_TASK_ID:?}" ;;
    explain)
        python -m machine_learning.bge_v2.window_pilot --run-root "$HORUS_BGE_V2_ROOT" explain --index "${SLURM_ARRAY_TASK_ID:?}" --shards "${HORUS_PILOT_SHARDS:-8}" ;;
    micro)
        python -m machine_learning.bge_v2.window_pilot --run-root "$HORUS_BGE_V2_ROOT" micro --index "${SLURM_ARRAY_TASK_ID:?}" ;;
    *) echo "Ação GPU inválida: $HORUS_PILOT_ACTION" >&2; exit 2 ;;
esac
