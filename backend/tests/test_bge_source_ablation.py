from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from machine_learning.bge_v2 import source_ablation as study


def _fixture_root(tmp_path: Path) -> Path:
    rows = []
    split = {"train_ids": [], "internal_validation_ids": [], "test_ids": []}
    for source in study.SOURCES:
        for index in range(4):
            sample_id = f"{source}:{index}"
            label = 1 if source == "Fraud-R1" else 0 if source == "MultiWOZ" else index % 2
            rows.append({"id": sample_id, "label": label, "dataset_origin": source,
                         "text_embedded": json.dumps([[float(label), *([0.0] * 1023)]])})
            key = ("train_ids", "train_ids", "internal_validation_ids", "test_ids")[index]
            split[key].append(sample_id)
    train_path = tmp_path / "datasets/dataset_train/processed/messages_transformer/bge_chunks.parquet"
    external_path = tmp_path / "datasets/dataset_validation/processed/messages_transformer/bge_chunks.parquet"
    train_path.parent.mkdir(parents=True)
    external_path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(train_path, index=False)
    pd.DataFrame([
        {"id": "KorCCVi:1", "label": 1, "dataset_origin": "KorCCVi",
         "text_embedded": json.dumps([[1.0, *([0.0] * 1023)]])},
        {"id": "Switchboard:1", "label": 0, "dataset_origin": "Switchboard",
         "text_embedded": json.dumps([[0.0, *([0.0] * 1023)]])},
    ]).to_parquet(external_path, index=False)
    for relative, value in (
        ("dataset_manifest.json", {"train": {"source_sha256": "train", "parquet_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(), "records": 28},
                                   "validation": {"source_sha256": "validation", "parquet_sha256": hashlib.sha256(external_path.read_bytes()).hexdigest(), "records": 2}}),
        ("results/protocol/transformer_split_manifest.json", split),
        ("results/transformer/finalists/bge/summary.json", {
            "configuration": {"num_heads": 2, "num_layers": 1, "hidden_dim": 16, "dropout": .1,
                              "batch_size": 4, "lr": 1e-6, "optimizer": "adamw", "weight_decay": 1e-4},
            "seeds": [{"seed": seed} for seed in study.SEEDS],
        }),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    return tmp_path


def test_masks_are_reproducible_label_matched_and_keep_fixed_evaluation(tmp_path):
    root = _fixture_root(tmp_path)
    manifest = study.prepare(root)
    assert len(manifest["masks"]) == 32
    assert len(manifest["tasks"]) == 96
    assert study.prepare(root) == manifest
    split = study._split_ids(root)
    train = set(split["train"])
    evaluation = set(split["internal_validation"] + split["test_internal"])
    for exclusion in study.EXCLUSIONS:
        matching = [mask for mask in manifest["masks"] if mask["excluded_sources"] == list(exclusion)]
        assert len(matching) == 4
        expected = matching[0]["removed_by_label"]
        for mask in matching:
            assert set(mask["removed_ids"]).issubset(train)
            assert not set(mask["removed_ids"]) & evaluation
            assert mask["removed_by_label"] == expected
            assert mask["train_count"] + len(mask["removed_ids"]) == len(train)
    assert study.pending(root) == list(range(96))


def test_pending_reuses_only_complete_verified_tasks(tmp_path):
    root = _fixture_root(tmp_path)
    manifest = study.prepare(root)
    task = manifest["tasks"][0]
    folder = study._task_dir(root, 0)
    folder.mkdir(parents=True)
    files = ("model.pth", "metrics.json", "history.csv", "selection.json",
             "predictions_internal_validation.npz",
             "predictions_test_internal.npz", "predictions_validation.npz")
    for name in files:
        (folder / name).write_bytes(name.encode())
    study_hash = study._digest([manifest["study_hash"], "full"])
    (folder / "complete.json").write_text(json.dumps({
        "study_hash": study_hash, "task": task,
        "checksums": {name: hashlib.sha256(name.encode()).hexdigest() for name in files},
    }), encoding="utf-8")
    assert study.pending(root) == list(range(1, 96))
    (folder / "metrics.json").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Cache corrompido"):
        study.pending(root)


def test_one_class_cohorts_mark_undefined_metrics():
    metrics = study._metrics(np.array([0, 0]), np.array([0, 1]), np.array([.2, .7]))
    assert metrics["f1_macro"] is None
    assert metrics["pr_auc"] is None
    assert metrics["roc_auc"] is None
    assert metrics["recall_scam"] is None
    assert metrics["false_positive_rate"] == .5


def test_matched_control_adjustment_keeps_seed_pairing():
    rows = []
    for seed in study.SEEDS:
        for kind, value, control_seed in (
            ("baseline", .6, None), ("ablation", .7, None),
            ("control", .61, 7301), ("control", .62, 7302), ("control", .63, 7303),
        ):
            rows.append({
                "seed": seed, "split": "validation", "cohort_source": "all",
                "excluded_sources": "Fraud-R1" if kind != "baseline" else "",
                "kind": kind, "control_seed": control_seed, "n": 10,
                **{metric: value for metric in (
                    "f1_macro", "f1_scam", "precision_scam", "recall_scam",
                    "pr_auc", "roc_auc", "accuracy",
                )},
            })
    paired, summary = study._comparisons(pd.DataFrame(rows))
    assert len(paired) == 3
    assert np.allclose(paired.f1_macro_delta_baseline, .1)
    assert np.allclose(paired.f1_macro_adjusted_gain, .08)
    assert summary.f1_macro_adjusted_gain_mean.item() == pytest.approx(.08)


def test_collector_requires_all_tasks_and_keeps_cached_comparisons(tmp_path, monkeypatch):
    root = _fixture_root(tmp_path)
    manifest = study.prepare(root)
    baseline = {"index": -1, "seed": 42, "mask_id": "baseline", "kind": "baseline",
                "excluded_sources": "", "control_seed": None, "split": "validation",
                "cohort_source": "all", "n": 2}
    metric_names = ("f1_macro", "f1_scam", "precision_scam", "recall_scam", "pr_auc", "roc_auc", "accuracy")
    monkeypatch.setattr(study, "_baseline_rows", lambda _: [
        {**baseline, "seed": seed, **{name: .6 for name in metric_names}}
        for seed in study.SEEDS
    ])
    with pytest.raises(RuntimeError, match="96/96"):
        study.collect(root)

    study_hash = study._digest([manifest["study_hash"], "full"])
    masks = {mask["mask_id"]: mask for mask in manifest["masks"]}
    required = ("model.pth", "metrics.json", "history.csv", "selection.json",
                "predictions_internal_validation.npz",
                "predictions_test_internal.npz", "predictions_validation.npz")
    for task in manifest["tasks"]:
        mask = masks[task["mask_id"]]
        value = .7 if mask["kind"] == "ablation" else {7301: .61, 7302: .62, 7303: .63}[mask["control_seed"]]
        directory = study._task_dir(root, task["index"])
        directory.mkdir(parents=True)
        metrics = {"study_hash": study_hash, "task": task, "mask_id": mask["mask_id"],
                   "kind": mask["kind"], "excluded_sources": mask["excluded_sources"],
                   "control_seed": mask["control_seed"],
                   "splits": {"validation": {"n": 2, **{name: value for name in metric_names}}},
                   "external_by_source": {}, "internal_test_by_source": {}}
        for name in required:
            (directory / name).write_bytes(json.dumps(metrics).encode() if name == "metrics.json" else name.encode())
        (directory / "complete.json").write_text(json.dumps({
            "study_hash": study_hash, "task": task,
            "checksums": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in required},
        }), encoding="utf-8")

    assert study.collect(root)["completed_tasks"] == 96
    summary = pd.read_csv(root / study.RESULTS_RELATIVE / "aggregates/comparison_summary.csv")
    assert len(summary) == 8
    assert np.allclose(summary.f1_macro_adjusted_gain_mean, .08)


def test_notebook_reads_absent_and_partial_cache_without_training(tmp_path, monkeypatch):
    notebook = json.loads((BACKEND / "notebooks/bge_explainability.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell.get("id") == "sourceablationload")
    seen = []
    namespace = {"BGE_RUN_ROOT": tmp_path, "pd": pd, "json": json,
                 "display": seen.append}
    exec(compile(source, "sourceablationload", "exec"), namespace)
    assert namespace["source_status"] == "ausente"

    root = tmp_path / study.RESULTS_RELATIVE
    task = {"index": 0, "seed": 42, "mask_id": "drop_fraud_r1"}
    (root / "tasks/000").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"study_hash": "test", "tasks": [task]}), encoding="utf-8")
    values = study._metrics(np.array([0, 1]), np.array([0, 1]), np.array([.1, .9]))
    metrics = {"task": task, "kind": "ablation", "excluded_sources": ["Fraud-R1"],
               "control_seed": None, "splits": {"validation": values},
               "external_by_source": {"KorCCVi": values}, "internal_test_by_source": {}}
    task_dir = root / "tasks/000"
    required = ("model.pth", "metrics.json", "history.csv", "selection.json",
                "predictions_internal_validation.npz",
                "predictions_test_internal.npz", "predictions_validation.npz")
    for name in required:
        (task_dir / name).write_bytes(json.dumps(metrics).encode() if name == "metrics.json" else name.encode())
    (root / "tasks/000/complete.json").write_text(json.dumps({
        "task": task, "study_hash": study._digest(["test", "full"]),
        "checksums": {name: hashlib.sha256((task_dir / name).read_bytes()).hexdigest() for name in required},
    }), encoding="utf-8")
    exec(compile(source, "sourceablationload", "exec"), namespace)
    assert namespace["source_status"] == "parcial"
    assert namespace["source_completed"] == 1
    assert len(namespace["source_metrics"]) == 2

    aggregate = root / "aggregates"
    aggregate.mkdir()
    tables = {
        "metrics.csv": namespace["source_metrics"],
        "comparison_by_seed.csv": pd.DataFrame([{"seed": 42, "excluded_sources": "Fraud-R1"}]),
        "comparison_summary.csv": pd.DataFrame([{
            "split": "validation", "cohort_source": "all", "excluded_sources": "Fraud-R1",
            "f1_macro_ablation_mean": .7, "f1_macro_baseline_mean": .6,
            "f1_macro_control_mean_mean": .62, "f1_macro_delta_baseline_mean": .1,
            "f1_macro_adjusted_gain_mean": .08, "f1_macro_adjusted_gain_std": .01,
        }]),
    }
    checksums = {}
    for name, table in tables.items():
        path = aggregate / name
        table.to_csv(path, index=False)
        checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (aggregate / "complete.json").write_text(json.dumps({
        "status": "complete", "study_hash": "test", "completed_tasks": 1,
        "checksums": checksums,
    }), encoding="utf-8")
    exec(compile(source, "sourceablationload", "exec"), namespace)
    assert namespace["source_status"] == "completo"
    assert namespace["source_completed"] == 1
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    namespace["plt"] = plt
    for identifier in ("sourceablationcompare", "sourceablationcohorts"):
        code = next("".join(cell["source"]) for cell in notebook["cells"]
                    if cell.get("id") == identifier)
        exec(compile(code, identifier, "exec"), namespace)
