#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_ROOT="$PROJECT_ROOT/backend/experiment_results/bge_expansion_v1"
SOURCE_ROOT="$HOME/HorusDatasetPreparation/data/generated_expansion_v1/final"
WINNER="$PROJECT_ROOT/backend/experiment_results/bge_new_dataset/v1/results/transformer/finalists/bge/summary.json"
SHARDS=16
VALIDATION_SHARDS=4
PARALLEL=4
SUBMIT=0
REUSE_PREPARED=0
AFTER=''
for arg in "$@"; do
  case "$arg" in
    --submit) SUBMIT=1 ;;
    --dry-run) SUBMIT=0 ;;
    --reuse-prepared) REUSE_PREPARED=1 ;;
    --after=*) AFTER="${arg#--after=}" ;;
    *) echo "Opção inválida: $arg" >&2; exit 2 ;;
  esac
done
if (( REUSE_PREPARED )) && [[ ! "$AFTER" =~ ^[0-9]+$ ]]; then
  echo "--reuse-prepared exige --after=JOBID" >&2; exit 2
fi
mkdir -p "$PROJECT_ROOT/logs"
if [[ ! -f "$SOURCE_ROOT/train.json" || ! -f "$SOURCE_ROOT/validation.json" ]]; then
  echo "Dataset expandido ainda não montado: $SOURCE_ROOT" >&2; exit 2
fi
if [[ ! -f "$WINNER" ]]; then
  echo "Configuração vencedora ausente: $WINNER" >&2; exit 2
fi
export HORUS_PROJECT_ROOT="$PROJECT_ROOT" HORUS_BGE_V2_ROOT="$RUN_ROOT"
export HORUS_SOURCE_ROOT="$SOURCE_ROOT" HORUS_WINNER_SUMMARY="$WINNER" HORUS_SHARDS="$SHARDS" HORUS_VALIDATION_SHARDS="$VALIDATION_SHARDS"
cpu="$PROJECT_ROOT/backend/slurm/bge_v2/run_expansion_cpu.sbatch"
gpu="$PROJECT_ROOT/backend/slurm/bge_v2/run_expansion_gpu.sbatch"
submit() {
  local action="$1" script="$2" array="$3" dependency="$4"
  local args=(--parsable --job-name="bge-exp-$action" --export="ALL,HORUS_ACTION=$action")
  [[ -n "$array" ]] && args+=(--array="$array")
  [[ -n "$dependency" ]] && args+=(--dependency="afterok:$dependency")
  if [[ "$script" == "$gpu" ]]; then
    args+=(--exclude=dl-01)
    if [[ "$action" == cache-* ]]; then args+=(--mem=48G); fi
  fi
  if (( SUBMIT )); then
    local id
    id="$(sbatch "${args[@]}" "$script")"
    echo "$action: $id" >&2
    printf '%s' "$id"
  else
    { printf 'sbatch'; printf ' %q' "${args[@]}" "$script"; printf '\n'; } >&2
    printf 'DRY_%s' "$action"
  fi
}
cd "$PROJECT_ROOT"
if (( REUSE_PREPARED )); then
  test -f "$RUN_ROOT/dataset_manifest.json" || { echo "Preparação ausente" >&2; exit 2; }
  prepare="$AFTER"
else
  prepare="$(submit prepare "$cpu" '' '')"
fi
canonical_train="$(submit canonical-train "$cpu" "0-$((SHARDS - 1))%$PARALLEL" "$prepare")"
canonical_validation="$(submit canonical-validation "$cpu" "0-$((VALIDATION_SHARDS - 1))%$PARALLEL" "$prepare")"
context_train="$(submit cache-train "$gpu" "0-$((10 * SHARDS - 1))%$PARALLEL" "$prepare")"
context_validation="$(submit cache-validation "$gpu" "0-$((10 * VALIDATION_SHARDS - 1))%$PARALLEL" "$context_train")"
cache="$(submit collect-cache "$cpu" "0-21%$PARALLEL" "$canonical_train:$canonical_validation:$context_validation")"
train="$(submit train "$gpu" "0-32%$PARALLEL" "$cache")"
submit collect-metrics "$cpu" '' "$train" >/dev/null
