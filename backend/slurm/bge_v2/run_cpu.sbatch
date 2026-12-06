#!/bin/bash
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

PROJECT_ROOT="${HORUS_PROJECT_ROOT:?}"
RUN_ROOT="${HORUS_BGE_V2_ROOT:?}"
ACTION="${HORUS_ACTION:?}"
SHARDS="${HORUS_SHARDS:-32}"
cd "$PROJECT_ROOT"
source /home/andrei.pinto/miniconda3/etc/profile.d/conda.sh
conda activate env_py_3_12
export PYTHONPATH="$PROJECT_ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
export HORUS_DATASETS_ROOT="$RUN_ROOT/datasets"
export HORUS_EXPERIMENT_ROOT="$RUN_ROOT/results"
CHECKPOINT_ROOT="$HORUS_EXPERIMENT_ROOT/transformer"
HIER_ROOT="$HORUS_EXPERIMENT_ROOT/transformer/studies/hierarchical_explainability"
CONTEXT_ROOT="$HIER_ROOT/context_blocks"

case "$ACTION" in
    source-ablation-prepare|source-ablation-collect)
        action=prepare
        [[ "$ACTION" == source-ablation-collect ]] && action=collect
        python -m machine_learning.bge_v2.source_ablation --run-root "$RUN_ROOT" "$action" ;;
    prepare)
        python -m machine_learning.bge_v2.dataset \
            --source-root "${HORUS_SOURCE_ROOT:?}" --run-root "$RUN_ROOT" ;;
    split-audit|search-collect|finalist-collect)
        args=(--run-root "$RUN_ROOT" "$ACTION")
        [[ "$ACTION" == search-collect ]] && args+=(--stage "${HORUS_STAGE:?}")
        python -m machine_learning.bge_v2.pipeline "${args[@]}" ;;
    study-manifest)
        python -m machine_learning.studies prepare --strategy transformer ;;
    heads-aggregate)
        python -c 'from machine_learning.studies.explainability import build_transformer_explainability_report; build_transformer_explainability_report()' ;;
    hierarchical-inventory)
        python -m machine_learning.studies hierarchical-study --action inventory --split all \
            --checkpoint-root "$CHECKPOINT_ROOT" --output-dir "$HIER_ROOT" ;;
    hierarchical-aggregate)
        python -m machine_learning.studies hierarchical-study --action aggregate --split all \
            --shard-count "$SHARDS" --output-dir "$HIER_ROOT" ;;
    saturation-aggregate)
        python -m machine_learning.studies hierarchical-study --action saturation-aggregate --split all \
            --shard-count "$SHARDS" --output-dir "$HIER_ROOT" ;;
    context-aggregate)
        python -m machine_learning.studies context-block-study --action aggregate \
            --shard-count "$SHARDS" --output-dir "$CONTEXT_ROOT" --device cpu ;;
    cohorts)
        python -m machine_learning.bge_v2.cohorts --run-root "$RUN_ROOT" ;;
    *) echo "Ação CPU inválida: $ACTION" >&2; exit 2 ;;
esac
