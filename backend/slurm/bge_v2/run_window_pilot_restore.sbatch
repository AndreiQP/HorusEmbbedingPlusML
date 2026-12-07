#!/bin/bash
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
set -euo pipefail

cd "${HORUS_PROJECT_ROOT:?}"
MAIN_ARRAY="${HORUS_MAIN_ARRAY:-200858}"
if [[ -n "$(squeue -h -j "$MAIN_ARRAY")" ]]; then
    scontrol update JobId="$MAIN_ARRAY" ArrayTaskThrottle=8
    echo "[headnode] limite do array $MAIN_ARRAY restaurado para 8"
else
    echo "[headnode] array $MAIN_ARRAY já terminou"
fi
