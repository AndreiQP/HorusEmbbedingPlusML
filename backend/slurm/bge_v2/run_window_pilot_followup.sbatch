#!/bin/bash
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail

cd "${HORUS_PROJECT_ROOT:?}"
SCRIPT_DIR="$PWD/backend/slurm/bge_v2"
RUN_NAME="${HORUS_RUN_NAME:-v1}"
MAX_PARALLEL="${HORUS_MAX_PARALLEL:-4}"
SHARDS="${HORUS_PILOT_SHARDS:-8}"
EXCLUDE="${HORUS_EXCLUDE_NODE:-dl-01}"
MAIN_ARRAY="${HORUS_MAIN_ARRAY:-200858}"

restore_now() {
    if [[ -n "$(squeue -h -j "$MAIN_ARRAY")" ]]; then
        scontrol update JobId="$MAIN_ARRAY" ArrayTaskThrottle=8
    fi
}

collect_job_id() {
    local result="$1" id
    id="$(printf '%s\n' "$result" | awk -F= '$1 == "PILOT_COLLECT_JOB" {print $2}' | tail -1)"
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "ID de coleta ausente" >&2; return 1; }
    printf '%s\n' "$id"
}

case "${HORUS_PILOT_FOLLOW_STAGE:?}" in
    after_smoke)
        if ! result="$(bash "$SCRIPT_DIR/submit_window_pilot.sh" --submit \
                --run-name "$RUN_NAME" --max-parallel "$MAX_PARALLEL" \
                --shards "$SHARDS" --exclude-node "$EXCLUDE")"; then
            restore_now
            echo "Smoke ou lançamento macro falhou; limite principal restaurado" >&2
            exit 1
        fi
        printf '%s\n' "$result"
        collect="$(collect_job_id "$result")" || { restore_now; exit 1; }
        follow="$(sbatch --parsable --dependency="afterany:$collect" \
            --job-name=bge2_pilot-followup --exclude="$EXCLUDE" \
            --export="ALL,HORUS_PILOT_FOLLOW_STAGE=after_macro,HORUS_PROJECT_ROOT=$PWD,HORUS_RUN_NAME=$RUN_NAME,HORUS_MAX_PARALLEL=$MAX_PARALLEL,HORUS_PILOT_SHARDS=$SHARDS,HORUS_EXCLUDE_NODE=$EXCLUDE,HORUS_MAIN_ARRAY=$MAIN_ARRAY" \
            "$SCRIPT_DIR/run_window_pilot_followup.sbatch")" || { restore_now; exit 1; }
        echo "[headnode] pós-macro=$follow dependência afterany:$collect"
        ;;
    after_macro)
        if ! result="$(bash "$SCRIPT_DIR/submit_window_pilot.sh" --submit-micro \
                --run-name "$RUN_NAME" --max-parallel "$MAX_PARALLEL" \
                --shards "$SHARDS" --exclude-node "$EXCLUDE")"; then
            restore_now
            echo "Macro incompleto ou micro indisponível; limite principal restaurado" >&2
            exit 1
        fi
        printf '%s\n' "$result"
        collect="$(collect_job_id "$result")" || { restore_now; exit 1; }
        restore="$(sbatch --parsable --dependency="afterany:$collect" \
            --job-name=bge2_pilot-restore --exclude="$EXCLUDE" \
            --export="ALL,HORUS_MAIN_ARRAY=$MAIN_ARRAY,HORUS_PROJECT_ROOT=$PWD" \
            "$SCRIPT_DIR/run_window_pilot_restore.sbatch")" || { restore_now; exit 1; }
        echo "[headnode] restauração=$restore dependência afterany:$collect"
        ;;
    *) echo "Etapa desconhecida: $HORUS_PILOT_FOLLOW_STAGE" >&2; exit 2 ;;
esac
