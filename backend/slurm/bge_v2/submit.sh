#!/bin/bash
# Execute somente no headnode após pull autorizado pelo usuário.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"
SOURCE_ROOT="$HOME/HorusDatasetPreparation/data/final"
RUN_NAME="v1"
SHARDS=32
MAX_PARALLEL=8
EXCLUDE_NODE=""
MODE=plan
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-name) shift; RUN_NAME="${1:?}" ;;
        --source-root) shift; SOURCE_ROOT="${1:?}" ;;
        --shards) shift; SHARDS="${1:?}" ;;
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
[[ "$SHARDS" =~ ^[1-9][0-9]*$ ]] || { echo "--shards inválido" >&2; exit 2; }
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo "--max-parallel inválido" >&2; exit 2; }
[[ -z "$EXCLUDE_NODE" || "$EXCLUDE_NODE" =~ ^[A-Za-z0-9_,.-]+$ ]] || { echo "--exclude-node inválido" >&2; exit 2; }
RUN_ROOT="$PROJECT_ROOT/backend/experiment_results/bge_new_dataset/$RUN_NAME"
CPU="$SCRIPT_DIR/run_cpu.sbatch"
GPU="$SCRIPT_DIR/run_gpu.sbatch"
BASE="ALL,HORUS_PROJECT_ROOT=$PROJECT_ROOT,HORUS_BGE_V2_ROOT=$RUN_ROOT,HORUS_SHARDS=$SHARDS"

if [[ "$MODE" == plan ]]; then
    echo "[headnode] source=$SOURCE_ROOT"
    echo "[headnode] run=$RUN_ROOT"
    echo "[headnode] prepare: 1 CPU; smoke: 1 GPU (etapas separadas)"
    echo "[headnode] search: 12 + 18 + 3 GPUs por etapa; finalistas: 3 GPUs"
    echo "[headnode] heads: 6 GPUs; hierárquico: $((2 * SHARDS)) GPUs; saturação: $((2 * SHARDS)) GPUs"
    echo "[headnode] contexto: 14 cache + 18 treino + $((28 * SHARDS)) explicação GPUs"
    echo "[headnode] limite concorrente=$MAX_PARALLEL GPUs L40S; shards=$SHARDS"
    [[ -n "$EXCLUDE_NODE" ]] && echo "[headnode] nós GPU excluídos=$EXCLUDE_NODE"
    echo "[headnode] use --prepare, depois --smoke, confira smoke/complete.json, então --submit"
    exit 0
fi

mkdir -p "$PROJECT_ROOT/logs"
cd "$PROJECT_ROOT"
submit_cpu() {
    local action="$1" dependency="${2:-}" stage="${3:-}"
    local opts=(--parsable --job-name="bge2_$action" --export="$BASE,HORUS_ACTION=$action,HORUS_STAGE=$stage,HORUS_SOURCE_ROOT=$SOURCE_ROOT")
    [[ -n "$dependency" ]] && opts+=(--dependency="afterok:$dependency")
    sbatch "${opts[@]}" "$CPU"
}
submit_gpu() {
    local action="$1" count="$2" dependency="$3" stage="${4:-}"
    local opts=(--parsable --job-name="bge2_$action" --array="0-$((count - 1))%$MAX_PARALLEL" \
        --export="$BASE,HORUS_ACTION=$action,HORUS_STAGE=$stage")
    [[ -n "$dependency" ]] && opts+=(--dependency="afterok:$dependency")
    [[ -n "$EXCLUDE_NODE" ]] && opts+=(--exclude="$EXCLUDE_NODE")
    sbatch "${opts[@]}" "$GPU"
}

if [[ "$MODE" == prepare ]]; then
    [[ ! -e "$RUN_ROOT/dataset_manifest.json" ]] || { echo "Dataset já preparado: $RUN_ROOT" >&2; exit 1; }
    prepare_id="$(submit_cpu prepare)"
    audit_id="$(submit_cpu split-audit "$prepare_id")"
    echo "[headnode] prepare=$prepare_id split-audit=$audit_id"
    exit 0
fi

[[ -s "$RUN_ROOT/dataset_manifest.json" && -s "$RUN_ROOT/results/protocol/dataset_audit.json" ]] || {
    echo "Preparação/split audit ausentes em $RUN_ROOT" >&2; exit 1;
}
if [[ "$MODE" == smoke ]]; then
    smoke_id="$(submit_gpu smoke 1 '')"
    echo "[headnode] smoke=$smoke_id"
    exit 0
fi

[[ -s "$RUN_ROOT/smoke/complete.json" ]] || {
    echo "Smoke completo ausente; rode --smoke e confira o relatório" >&2; exit 1;
}
python - "$RUN_ROOT/smoke/complete.json" "$RUN_ROOT/dataset_manifest.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
manifest = json.load(open(sys.argv[2], encoding="utf-8"))
assert report.get("status") == "passed", "Smoke não aprovado"
assert report.get("source_sha256") == {name: manifest[name]["source_sha256"] for name in ("train", "validation")}, "Smoke pertence a outra origem"
PY

previous=""
for stage in architecture capacity optimizer; do
    case "$stage" in
        architecture) count=12 ;;
        capacity) count=18 ;;
        optimizer) count=3 ;;
    esac
    task_id="$(submit_gpu search "$count" "$previous" "$stage")"
    previous="$(submit_cpu search-collect "$task_id" "$stage")"
    echo "[headnode] $stage tasks=$task_id collect=$previous"
done
task_id="$(submit_gpu finalist 3 "$previous")"
previous="$(submit_cpu finalist-collect "$task_id")"
echo "[headnode] finalists tasks=$task_id collect=$previous"
previous="$(submit_cpu study-manifest "$previous")"
task_id="$(submit_gpu heads 6 "$previous")"
previous="$(submit_cpu heads-aggregate "$task_id")"
echo "[headnode] heads tasks=$task_id aggregate=$previous"
previous="$(submit_cpu hierarchical-inventory "$previous")"
task_id="$(submit_gpu hierarchical "$((2 * SHARDS))" "$previous")"
previous="$(submit_cpu hierarchical-aggregate "$task_id")"
echo "[headnode] hierarchical tasks=$task_id aggregate=$previous"
task_id="$(submit_gpu saturation "$((2 * SHARDS))" "$previous")"
previous="$(submit_cpu saturation-aggregate "$task_id")"
echo "[headnode] saturation tasks=$task_id aggregate=$previous"
task_id="$(submit_gpu context-cache 14 "$previous")"
previous="$(submit_gpu context-train 18 "$task_id")"
task_id="$(submit_gpu context-explain "$((28 * SHARDS))" "$previous")"
previous="$(submit_cpu context-aggregate "$task_id")"
echo "[headnode] context cache/train/explain/aggregate: $previous"
previous="$(submit_cpu cohorts "$previous")"
echo "[headnode] cohorts=$previous"
