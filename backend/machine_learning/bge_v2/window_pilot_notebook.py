"""Leitura sem treino nem inferência dos artefatos do piloto no notebook."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .pipeline import _sha256

CSV_TABLES = ("observed_metadata", "classification_metrics", "source_class_metrics",
              "cohort_metrics", "canonical_agreement", "paired_comparison")
PARQUET_TABLES = ("predictions", "metric_summary", "category_summary",
                  "quantity_points", "stability", "span_effects", "random_controls")


def read_pilot_cache(run_root: Path) -> dict:
    study = Path(run_root) / "results/bge_v2/window_pilot/v1"
    manifest_path = study / "manifest.json"
    if not manifest_path.exists():
        return {"status": "absent", "progress": {}, "tables": {}, "comparison": {}}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aggregate = study / "aggregates"
    progress_path = aggregate / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {
        "status": "partial", "macro_completed": 0, "macro_total": 64,
        "micro_completed": 0, "micro_total": 16,
        "macro_missing_indices": list(range(64)), "micro_missing_indices": list(range(16)),
    }
    if progress.get("study_hash", manifest["study_hash"]) != manifest["study_hash"]:
        raise ValueError("Progresso de outro piloto")
    marker_path = aggregate / "complete.json"
    if marker_path.exists():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("status") != "complete" or marker.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Agregado completo de outro piloto")
        for filename, digest in marker["checksums"].items():
            if _sha256(aggregate / filename) != digest:
                raise ValueError(f"Checksum inválido: {filename}")
        status = "complete"
    else:
        status = "partial"
    tables = {}
    for name in CSV_TABLES:
        path = aggregate / f"{name}.csv"
        if path.is_file():
            try:
                tables[name] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                tables[name] = pd.DataFrame()
        else:
            tables[name] = pd.DataFrame()
    for name in PARQUET_TABLES:
        path = aggregate / f"{name}.parquet"
        tables[name] = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    comparison = {}
    comparison_root = study / "full_comparison"
    full_marker = comparison_root / "complete.json"
    if full_marker.exists():
        record = json.loads(full_marker.read_text(encoding="utf-8"))
        if record.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Comparação final de outro piloto")
        full_study = (Path(run_root) / "results/transformer/studies"
                      / "hierarchical_explainability/context_blocks/manifest.json")
        if _sha256(full_study) != record.get("full_manifest_sha256"):
            raise ValueError("Manifesto do array completo mudou após a comparação")
        for name, digest in record["paired_checksums"].items():
            if _sha256(comparison_root / name) != digest:
                raise ValueError(f"Checksum inválido: {name}")
        for name in ("paired_equality", "population_metrics", "weighted_comparison",
                     "retrained_separate"):
            path = comparison_root / f"{name}.parquet"
            comparison[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return {"status": status, "progress": progress, "tables": tables,
            "comparison": comparison, "study_hash": manifest["study_hash"]}
