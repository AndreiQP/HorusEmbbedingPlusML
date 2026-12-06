#!/bin/bash
# Execute no headnode após pull autorizado. Nunca submete a pipeline BGE principal.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"
RUN_NAME=v1
MAX_PARALLEL=8
EXCLUDE_NODE=dl-01
MODE=plan
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name) shift; RUN_NAME="${1:?}" ;;
        --max-parallel) shift; MAX_PARALLEL="${1:?}" ;;
        --exclude-node) shift; EXCLUDE_NODE="${1:?}" ;;
        --prepare) MODE=prepare ;;
        --smoke) MODE=smoke ;;
        --submit) MODE=submit ;;
        --dry-run) MODE=plan ;;
        *) echo "Opção inválida: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--run-name inválido" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo "--max-parallel inválido" >&2; exit 2; }
[[ "$EXCLUDE_NODE" =~ ^[A-Za-z0-9_,.-]+$ ]] || { echo "--exclude-node inválido" >&2; exit 2; }

RUN_ROOT="$PROJECT_ROOT/backend/experiment_results/bge_new_dataset/$RUN_NAME"
STUDY_ROOT="$RUN_ROOT/results/bge_v2/source_ablation/v1"
CPU="$SCRIPT_DIR/run_cpu.sbatch"
GPU="$SCRIPT_DIR/run_gpu.sbatch"
CPU_PYTHON=/home/andrei.pinto/miniconda3/envs/env_py_3_12/bin/python
BASE="ALL,HORUS_PROJECT_ROOT=$PROJECT_ROOT,HORUS_BGE_V2_ROOT=$RUN_ROOT,HORUS_SHARDS=32"

if [[ "$MODE" == plan ]]; then
    echo "[headnode] run=$RUN_ROOT"
    echo "[headnode] study=$STUDY_ROOT"
    echo "[headnode] prepare: 1 CPU; smoke: 1 GPU; tasks: até 96 GPUs; collect: 1 CPU"
    echo "[headnode] concorrência=$MAX_PARALLEL L40S; nó excluído=$EXCLUDE_NODE"
    exit 0
fi

mkdir -p "$PROJECT_ROOT/logs"
cd "$PROJECT_ROOT"
if [[ "$MODE" == prepare ]]; then
    sbatch --parsable --job-name=bge2_source-prepare \
        --export="$BASE,HORUS_ACTION=source-ablation-prepare" "$CPU"
    exit 0
fi

[[ -s "$STUDY_ROOT/manifest.json" ]] || { echo "Prepare o manifesto primeiro: $STUDY_ROOT" >&2; exit 1; }
if [[ "$MODE" == smoke ]]; then
    sbatch --parsable --job-name=bge2_source-smoke --exclude="$EXCLUDE_NODE" \
        --export="$BASE,HORUS_ACTION=source-ablation-smoke" "$GPU"
    exit 0
fi

"$CPU_PYTHON" - "$STUDY_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
smoke = json.loads((root / "smoke/complete.json").read_text(encoding="utf-8"))
assert smoke["status"] == "passed" and smoke["study_hash"] == manifest["study_hash"], "Smoke incompatível"
PY
if [[ -n "$(squeue -h -u "$USER" -n bge2_source-task,bge2_source-collect)" ]]; then
    echo "Já há tarefas/coleta de fontes ativas; espere terminar antes de retomar" >&2
    exit 1
fi
pending="$(PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}" \
    "$CPU_PYTHON" -m machine_learning.bge_v2.source_ablation \
    --run-root "$RUN_ROOT" pending --format csv)"
if [[ -n "$pending" ]]; then
    task_id="$(sbatch --parsable --job-name=bge2_source-task \
        --array="${pending}%${MAX_PARALLEL}" --exclude="$EXCLUDE_NODE" \
        --export="$BASE,HORUS_ACTION=source-ablation-task" "$GPU")"
    # A coleta também roda se algum shard falhar, para registrar os índices faltantes.
    dependency=(--dependency="afterany:$task_id")
    echo "[headnode] tarefas=$task_id índices=$pending"
else
    dependency=()
    echo "[headnode] todas as 96 tarefas já estão completas"
fi
collect_id="$(sbatch --parsable --job-name=bge2_source-collect "${dependency[@]}" \
    --export="$BASE,HORUS_ACTION=source-ablation-collect" "$CPU")"
echo "[headnode] agregação=$collect_id"
