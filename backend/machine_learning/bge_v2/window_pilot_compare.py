"""Comparação por ID entre o piloto congelado e o estudo contextual completo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import _atomic_json, _sha256
from .window_pilot import (_old_cache, _study, _weighted_metrics,
                           _root, validate_prepared, QUOTAS, SOURCE_POPULATION,
                           SEEDS, SPLITS)

SHARED = ("speaker_block_4", "chronological_window_4", "chronological_window_8")
TABLES = {
    "conversation_metrics": (("sample_id", "split", "representation", "model_mode", "seed"),
                             ("label", "predicted_label", "baseline_logit", "baseline_probability_scam")),
    "unit_effects": (("sample_id", "split", "representation", "model_mode", "seed", "model_index"),
                     ("delta_logit", "perturbed_logit", "class_support_delta")),
    "fidelity": (("sample_id", "split", "representation", "model_mode", "seed", "ranking_policy", "top_k"),
                 ("comprehensiveness_logit_aligned", "sufficiency_distance_logit",
                  "unique_messages_covered", "coverage_fraction", "redundancy_gap_logit")),
}


def _verified_shards(full_root: Path, manifest: dict, shards: int) -> dict:
    """Lê marcadores e verifica as tabelas usadas na comparação."""
    records = {}
    for rep in SHARED:
        for split in SPLITS:
            expected = manifest["existing_cache_checksums"][f"{rep}:{split}"]
            for index in range(shards):
                folder = (full_root / "explanations" / rep / "frozen_probe" / split
                          / f"shard-{index:05d}")
                marker = folder / "complete.json"
                record = json.loads(marker.read_text(encoding="utf-8"))
                if record.get("status") != "complete" or record.get("cache_fingerprints") != expected:
                    raise ValueError(f"Proveniência incompatível: {marker}")
                for table in TABLES:
                    path = folder / f"{table}.parquet"
                    if _sha256(path) != record.get("checksums", {}).get(path.name):
                        raise ValueError(f"Checksum inválido: {path}")
                records[f"{rep}:{split}:{index}"] = _sha256(marker)
    return records


def _paired_table(pilot_path: Path, full_path: Path, table: str,
                  rep: str, split: str, ids: list[str]) -> dict:
    keys, values = TABLES[table]
    cols = list(keys) + list(values)
    filters = [("representation", "==", rep), ("split", "==", split),
               ("model_mode", "==", "frozen_probe"), ("sample_id", "in", ids)]
    pilot = pd.read_parquet(pilot_path, columns=cols, filters=filters)
    full = pd.read_parquet(full_path, columns=cols, filters=filters)
    for frame in (pilot, full):
        frame["sample_id"] = frame.sample_id.astype(str)
        if frame.duplicated(list(keys)).any():
            raise ValueError(f"Chaves duplicadas em {table}/{rep}/{split}")
    joined = pilot.merge(full, on=list(keys), suffixes=("_pilot", "_full"),
                         validate="one_to_one", indicator=True, how="outer")
    if not joined._merge.eq("both").all():
        raise ValueError(f"Linhas ausentes em {table}/{rep}/{split}: {joined._merge.value_counts().to_dict()}")
    mismatches = {}
    for value in values:
        left, right = joined[f"{value}_pilot"], joined[f"{value}_full"]
        if pd.api.types.is_numeric_dtype(left):
            unequal = ~np.isclose(left.to_numpy(float), right.to_numpy(float),
                                  rtol=1e-5, atol=1e-5, equal_nan=True)
        else:
            unequal = ~left.fillna("Unknown").eq(right.fillna("Unknown")).to_numpy()
        mismatches[value] = int(unequal.sum())
    return {"table": table, "representation": rep, "split": split,
            "pilot_rows": len(pilot), "full_rows": len(full),
            **{f"mismatch_{key}": count for key, count in mismatches.items()}}


def compare_full(run_root: Path) -> dict:
    root = _root(run_root)
    pilot = _study(root) / "aggregates"
    pilot_complete = json.loads((pilot / "complete.json").read_text(encoding="utf-8"))
    manifest = validate_prepared(root)
    output = _study(root) / "full_comparison"
    if pilot_complete.get("study_hash") != manifest["study_hash"]:
        raise ValueError("Piloto completo de outra origem")
    for name, digest in pilot_complete["checksums"].items():
        if _sha256(pilot / name) != digest:
            raise ValueError(f"Agregado do piloto corrompido: {name}")
    prior_marker = output / "complete.json"
    if prior_marker.exists():
        prior = json.loads(prior_marker.read_text(encoding="utf-8"))
        if prior.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Comparação anterior de outra origem")
        for name, digest in prior["paired_checksums"].items():
            if _sha256(output / name) != digest:
                raise ValueError(f"Comparação anterior corrompida: {name}")
        return {"status": "reused", "pairs": len(pd.read_parquet(output / "paired_equality.parquet"))}
    full = _old_cache(root).parent
    full_manifest_path = full / "manifest.json"
    full_manifest = json.loads(full_manifest_path.read_text(encoding="utf-8"))
    if not set(SHARED).issubset(full_manifest["representations"]):
        raise ValueError("Representações ausentes no array completo")
    shards = int(full_manifest["expected_shards"])
    shard_hashes = _verified_shards(full, manifest, shards)
    full_aggregate = full / "aggregates"
    for table in TABLES:
        if not (full_aggregate / f"{table}.parquet").is_file():
            raise FileNotFoundError(full_aggregate / f"{table}.parquet")
    rows = []
    for rep in SHARED:
        for split in SPLITS:
            ids = manifest["selected_ids" if split == "test_internal" else "external_ids"]
            for table in TABLES:
                rows.append(_paired_table(pilot / f"{table}.parquet",
                                          full_aggregate / f"{table}.parquet",
                                          table, rep, split, ids))
    paired = pd.DataFrame(rows)
    if paired.filter(like="mismatch_").to_numpy().sum():
        raise ValueError("Predições ou efeitos do piloto diferem do array completo")
    from machine_learning.studies.context_block_explainability import _atomic_parquet
    output.mkdir(parents=True, exist_ok=True)
    _atomic_parquet(output / "paired_equality.parquet", paired)
    full_predictions = pd.read_parquet(full_aggregate / "conversation_metrics.parquet",
                                       columns=["sample_id", "split", "representation", "model_mode",
                                                "seed", "label", "predicted_label", "baseline_probability_scam"])
    full_predictions["sample_id"] = full_predictions.sample_id.astype(str)
    weights = {source: population / QUOTAS[source]
               for source, population in SOURCE_POPULATION.items()}
    metadata = pd.read_parquet(_study(root) / "metadata.parquet",
                               columns=["id", "split", "dataset_origin"])
    metrics = []
    for rep in SHARED:
        for seed in SEEDS:
            view = full_predictions[full_predictions.representation.eq(rep)
                                    & full_predictions.model_mode.eq("frozen_probe")
                                    & full_predictions.seed.eq(seed)]
            for split, expected in (("validation", 5257), ("test_internal", 8383)):
                all_rows = view[view.split.eq(split)]
                if len(all_rows) != expected or all_rows.sample_id.nunique() != expected:
                    raise ValueError(f"Cobertura do array completo: {rep}/{split}/{seed}")
                metrics.append({"representation": rep, "seed": seed, "split": split,
                                "population": "complete", **_weighted_metrics(all_rows, np.ones(len(all_rows)))})
                if split == "test_internal":
                    sampled = all_rows[all_rows.sample_id.isin(manifest["selected_ids"])].merge(
                        metadata[metadata.split.eq(split)], left_on="sample_id", right_on="id",
                        validate="one_to_one")
                    if len(sampled) != 2105:
                        raise ValueError("Amostra interna não contida no array completo")
                    metrics.append({"representation": rep, "seed": seed, "split": split,
                                    "population": "sample_weighted_by_source",
                                    **_weighted_metrics(sampled, sampled.dataset_origin.map(weights).to_numpy(float))})
    metrics_frame = pd.DataFrame(metrics)
    _atomic_parquet(output / "population_metrics.parquet", metrics_frame)
    pilot_metrics = pd.read_csv(pilot / "classification_metrics.csv")
    pilot_metrics = pilot_metrics[pilot_metrics.dataset_origin.eq("ALL")]
    key = ["representation", "seed", "split"]
    complete_metrics = metrics_frame[metrics_frame.population.eq("complete")]
    weighted_metrics = metrics_frame[metrics_frame.population.eq("sample_weighted_by_source")]
    comparison = pilot_metrics.merge(complete_metrics, on=key, suffixes=("_pilot", "_full"),
                                     validate="one_to_one")
    comparison = comparison.merge(weighted_metrics[key + ["f1_macro", "pr_auc",
                                                      "precision_scam", "recall_scam"]],
                                  on=key, how="left", validate="one_to_one",
                                  suffixes=("", "_weighted_sample"))
    for metric in ("f1_macro", "pr_auc", "precision_scam", "recall_scam"):
        comparison[f"delta_pilot_minus_full_{metric}"] = (
            comparison[f"{metric}_pilot"] - comparison[f"{metric}_full"])
        if metric in comparison and "test_internal" in set(comparison.split):
            internal = comparison[comparison.split.eq("test_internal")]
            if not np.allclose(internal[f"{metric}_pilot"],
                               internal[metric], rtol=1e-5, atol=1e-5, equal_nan=True):
                raise ValueError(f"Métrica ponderada piloto/array diverge: {metric}")
        external = comparison[comparison.split.eq("validation")]
        if not np.allclose(external[f"{metric}_pilot"], external[f"{metric}_full"],
                           rtol=1e-5, atol=1e-5, equal_nan=True):
            raise ValueError(f"Métrica externa piloto/array diverge: {metric}")
    _atomic_parquet(output / "weighted_comparison.parquet", comparison)
    retrained_path = full_aggregate / "classification_metrics.parquet"
    if retrained_path.exists():
        retrained = pd.read_parquet(retrained_path)
        retrained = retrained[retrained.model_mode.eq("retrained")]
        _atomic_parquet(output / "retrained_separate.parquet", retrained)
    result = {"status": "complete", "study_hash": manifest["study_hash"],
              "full_manifest_sha256": _sha256(full_manifest_path),
              "full_shard_markers": shard_hashes,
              "paired_checksums": {name: _sha256(output / name) for name in
                                   ("paired_equality.parquet", "population_metrics.parquet",
                                    "weighted_comparison.parquet")}}
    _atomic_json(output / "complete.json", result)
    return {"status": "complete", "pairs": len(paired), "full_shards": len(shard_hashes)}
