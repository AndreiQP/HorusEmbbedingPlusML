#!/bin/bash
# Execute apenas no headnode, depois de commit/push local e pull autorizados.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"
RUN_NAME=v1
MODE=plan
MAX_PARALLEL=4
SHARDS=8
EXCLUDE_NODE=dl-01
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name) shift; RUN_NAME="${1:?}" ;;
        --max-parallel) shift; MAX_PARALLEL="${1:?}" ;;
        --shards) shift; SHARDS="${1:?}" ;;
        --exclude-node) shift; EXCLUDE_NODE="${1:?}" ;;
        --dry-run) MODE=plan ;;
        --prepare) MODE=prepare ;;
        --smoke) MODE=smoke ;;
        --submit) MODE=submit ;;
        --submit-micro) MODE=micro ;;
        --collect) MODE=collect ;;
        --compare-full) MODE=compare-full ;;
        *) echo "Opção inválida: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Nome inválido" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo "Concorrência inválida" >&2; exit 2; }
(( MAX_PARALLEL <= 4 )) || { echo "O piloto aceita no máximo 4 GPUs simultâneas" >&2; exit 2; }
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "Shards inválidos" >&2; exit 2; }
[[ "$EXCLUDE_NODE" =~ ^[A-Za-z0-9_,.-]+$ ]] || { echo "Nó inválido" >&2; exit 2; }
RUN_ROOT="$PROJECT_ROOT/backend/experiment_results/bge_new_dataset/$RUN_NAME"
STUDY="$RUN_ROOT/results/bge_v2/window_pilot/v1"
GPU="$SCRIPT_DIR/run_window_pilot_gpu.sbatch"
CPU="$SCRIPT_DIR/run_window_pilot_cpu.sbatch"
CPU_PYTHON=/home/andrei.pinto/miniconda3/envs/env_py_3_12/bin/python
BASE="ALL,HORUS_PROJECT_ROOT=$PROJECT_ROOT,HORUS_BGE_V2_ROOT=$RUN_ROOT,HORUS_PILOT_SHARDS=$SHARDS"
if [[ "$MODE" == plan ]]; then
    echo "[headnode] piloto=$STUDY"
    echo "[headnode] cache speaker_block_8: 2 GPUs; explicação: $((8 * SHARDS)) GPUs; micro: 16 GPUs"
    echo "[headnode] concorrência máxima=$MAX_PARALLEL L40S; nó excluído=$EXCLUDE_NODE"
    echo "[headnode] prepare -> smoke -> submit -> submit-micro -> compare-full após o array principal"
    exit 0
fi
mkdir -p "$PROJECT_ROOT/logs"
cd "$PROJECT_ROOT"
submit_cpu() {
    local action="$1" dependency="${2:-}"
    local opts=(--parsable --job-name="bge2_pilot-$action" --exclude="$EXCLUDE_NODE" --export="$BASE,HORUS_PILOT_ACTION=$action")
    [[ -n "$dependency" ]] && opts+=(--dependency="afterany:$dependency")
    sbatch "${opts[@]}" "$CPU"
}
submit_gpu() {
    local action="$1" array="$2" dependency="${3:-}"
    local opts=(--parsable --job-name="bge2_pilot-$action" --array="$array" --exclude="$EXCLUDE_NODE" --export="$BASE,HORUS_PILOT_ACTION=$action")
    [[ -n "$dependency" ]] && opts+=(--dependency="afterany:$dependency")
    sbatch "${opts[@]}" "$GPU"
}
if [[ "$MODE" == prepare ]]; then
    submit_cpu prepare
    exit 0
fi
[[ -s "$STUDY/manifest.json" ]] || { echo "Manifesto ausente; use --prepare" >&2; exit 1; }
if [[ "$MODE" == smoke ]]; then
    submit_gpu smoke "0"
    exit 0
fi
if [[ -n "$(squeue -h -u "$USER" -n bge2_pilot-cache,bge2_pilot-explain,bge2_pilot-micro,bge2_pilot-collect)" ]]; then
    echo "Já há tarefas do piloto na fila; aguarde antes de retomar" >&2
    exit 1
fi
[[ -s "$STUDY/smoke/complete.json" ]] || { echo "Smoke ausente; use --smoke" >&2; exit 1; }
"$CPU_PYTHON" - "$STUDY" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/"manifest.json").read_text())
smoke=json.loads((root/"smoke/complete.json").read_text())
assert smoke.get("status")=="passed" and smoke.get("study_hash")==manifest.get("study_hash")
PY
if [[ "$MODE" == submit ]]; then
    cache_indices="$(PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" -m machine_learning.bge_v2.window_pilot --run-root "$RUN_ROOT" pending --stage cache --format csv)"
    dependency=""
    if [[ -n "$cache_indices" ]]; then
        dependency="$(submit_gpu cache "${cache_indices}%${MAX_PARALLEL}")"
        echo "[headnode] cache=$dependency"
    fi
    explain_indices="$(PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" -m machine_learning.bge_v2.window_pilot --run-root "$RUN_ROOT" pending --stage explain --shards "$SHARDS" --format csv)"
    if [[ -n "$explain_indices" ]]; then
        task_id="$(submit_gpu explain "${explain_indices}%${MAX_PARALLEL}" "$dependency")"
        echo "[headnode] explicação=$task_id"
        dependency="$task_id"
    fi
    collect_id="$(submit_cpu collect "$dependency")"
    echo "[headnode] agregação=$collect_id"
    echo "PILOT_COLLECT_JOB=$collect_id"
elif [[ "$MODE" == micro ]]; then
    explanation_pending="$(PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" -m machine_learning.bge_v2.window_pilot --run-root "$RUN_ROOT" pending --stage explain --shards "$SHARDS" --format csv)"
    [[ -z "$explanation_pending" ]] || { echo "Explicações incompletas: $explanation_pending" >&2; exit 1; }
    prep_id="$(submit_cpu prepare-micro)"
    task_id="$(submit_gpu micro "0-15%${MAX_PARALLEL}" "$prep_id")"
    collect_id="$(submit_cpu collect "$task_id")"
    echo "[headnode] micro-prepare=$prep_id micro=$task_id agregação=$collect_id"
    echo "PILOT_COLLECT_JOB=$collect_id"
elif [[ "$MODE" == collect || "$MODE" == compare-full ]]; then
    echo "[headnode] $MODE=$(submit_cpu "$MODE")"
fi
