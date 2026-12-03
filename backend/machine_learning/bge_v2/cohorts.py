"""Publica resultados gerais e recortes usando metadados preservados do JSON final."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import _atomic_json, configure


GROUPS = ("dataset_origin", "semantic_origin", "origin", "quality_status", "category",
          "subcategory", "scenario",
          "content_type", "interaction_type", "auxiliary", "training_eligible")
METRICS = {
    "heads": ("attention_entropy", "attended_distance", "recent_attention"),
    "turn_occlusion": ("delta_logit",),
    "hierarchical": ("baseline_probability", "n_turns", "comprehensiveness", "sufficiency_gap"),
    "context": ("n_units", "baseline_probability", "coverage_fraction", "redundancy_ratio"),
}


def _metadata(root: Path) -> pd.DataFrame:
    columns = ["id", *GROUPS, "label", "parent_id"]
    frames = []
    for folder, split in (("dataset_train", "test_internal"), ("dataset_validation", "validation")):
        path = root / "datasets" / folder / "processed/messages_transformer/bge_chunks.parquet"
        frame = pd.read_parquet(path, columns=columns).rename(columns={"id": "sample_id"})
        frame["split"] = split
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["split", "sample_id"]).any():
        raise ValueError("IDs duplicados nos metadados")
    return result


def _summarize(name: str, frame: pd.DataFrame, metadata: pd.DataFrame, output: Path) -> dict:
    if frame.empty:
        raise ValueError(f"Tabela de estudo vazia: {name}")
    frame = frame.copy()
    frame = frame.drop(columns=[field for field in GROUPS if field in frame.columns])
    frame["sample_id"] = frame.sample_id.astype(str)
    joined = frame.merge(metadata, on=["split", "sample_id"], how="left",
                         validate="many_to_one", suffixes=("", "_source"), indicator=True)
    missing = joined.loc[joined._merge.ne("both"), ["split", "sample_id"]].drop_duplicates()
    if not missing.empty:
        raise ValueError(f"Metadados ausentes em {name}: {missing.head(5).to_dict('records')}")
    dimensions = [field for field in ("split", "representation", "model_mode", "seed", "layer", "head")
                  if field in joined.columns]
    metric_names = [field for field in METRICS[name] if field in joined.columns
                    and pd.api.types.is_numeric_dtype(joined[field])]
    if not metric_names:
        numeric = joined.select_dtypes(include=np.number).columns
        metric_names = [field for field in numeric if field not in
                        {"label", "label_source", "seed", "layer", "head", "predicted_label", "turn_index"}]
    summaries = []
    for group in (None, *GROUPS):
        working = joined.copy()
        if group is None:
            working["cohort"] = "all"
        else:
            working["cohort"] = working[group].fillna("Unknown").astype(str)
        for metric in metric_names:
            values = working[dimensions + ["cohort", "sample_id", metric]].copy()
            values[metric] = pd.to_numeric(values[metric], errors="coerce")
            values = values[np.isfinite(values[metric])]
            if values.empty:
                continue
            aggregate = values.groupby([*dimensions, "cohort"], dropna=False, as_index=False).agg(
                n_records=("sample_id", "nunique"), n_values=(metric, "size"),
                mean=(metric, "mean"), median=(metric, "median"), std=(metric, "std"),
            )
            aggregate["cohort_field"] = group or "overall"
            aggregate["metric"] = metric
            summaries.append(aggregate)
    if not summaries:
        raise ValueError(f"Nenhuma métrica agregável em {name}")
    destination = output / f"{name}_cohorts.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(summaries, ignore_index=True).to_csv(destination, index=False)
    return {"rows": len(frame), "unique_ids": int(joined.sample_id.nunique()),
            "metrics": metric_names, "path": str(destination)}


def build(root: Path) -> dict:
    root = configure(root)
    metadata = _metadata(root)
    studies = root / "results/transformer/studies"
    output = root / "results/bge_v2/cohorts"
    tables = {}
    heads_root = studies / "explainability/bge"
    head_paths = list(heads_root.glob("seed_*/*/head_samples.csv"))
    occlusion_paths = list(heads_root.glob("seed_*/*/turn_occlusion.csv"))
    if not head_paths or not occlusion_paths:
        raise FileNotFoundError("Heads/oclusão incompletos")
    tables["heads"] = pd.concat([pd.read_csv(path) for path in head_paths], ignore_index=True)
    tables["turn_occlusion"] = pd.concat([pd.read_csv(path) for path in occlusion_paths], ignore_index=True)
    hierarchy = studies / "hierarchical_explainability"
    global_paths = [hierarchy / split / "conversation_metrics.parquet" for split in ("test_internal", "validation")]
    if any(not path.is_file() for path in global_paths):
        raise FileNotFoundError("Agregado hierárquico incompleto")
    tables["hierarchical"] = pd.concat([pd.read_parquet(path) for path in global_paths], ignore_index=True)
    context_path = hierarchy / "context_blocks/aggregates/conversation_metrics.parquet"
    if not context_path.is_file():
        raise FileNotFoundError(context_path)
    tables["context"] = pd.read_parquet(context_path)
    report = {name: _summarize(name, frame, metadata, output) for name, frame in tables.items()}
    report["metadata_records"] = len(metadata)
    _atomic_json(output / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.run_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
