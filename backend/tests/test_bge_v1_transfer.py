"""Checks for v1-to-new-validation inference and paired cache integrity."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from machine_learning.bge_v2.pipeline import _atomic_json, _sha256
from machine_learning.bge_v2.v1_transfer import (
    SEEDS, _complete, _new_predictions, _predict_batches, _task_signature,
    aggregate,
)


class MeanFirstDimension(torch.nn.Module):
    def forward(self, vectors, padding_mask=None):
        valid = (~padding_mask).float()
        return ((vectors[:, :, 0] * valid).sum(dim=1) / valid.sum(dim=1)).unsqueeze(1)


def _validation_frame() -> pd.DataFrame:
    rows = []
    for index, (label, source) in enumerate(((0, "A"), (1, "A"), (0, "B"), (1, "B"))):
        values = np.zeros((110 if index == 0 else 2, 1024), dtype=np.float32)
        values[:, 0] = 2 if label else -2
        if index == 0:
            values[:10, 0] = 50  # The last-100 policy must drop these messages.
        rows.append({"id": f"id-{index}", "label": label, "dataset_origin": source,
                     "category": "Unknown", "subcategory": "Unknown", "scenario": "Unknown",
                     "semantic_origin": "unknown", "origin": "original_dataset",
                     "quality_status": "Unknown", "n_messages": len(values),
                     "text_embedded": values.tolist()})
    return pd.DataFrame(rows)


def test_streamed_inference_uses_last_100_and_keeps_ids(tmp_path):
    path = tmp_path / "validation.parquet"
    _validation_frame().to_parquet(path, index=False)
    result = _predict_batches(MeanFirstDimension(), path, torch.device("cpu"))
    assert result.id.tolist() == [f"id-{index}" for index in range(4)]
    assert result.predicted_label.tolist() == [0, 1, 0, 1]
    assert result.iloc[0].probability_scam < 0.5
    assert result.n_messages.tolist() == [110, 2, 2, 2]


def test_new_prediction_alignment_and_checksum(tmp_path):
    prediction = tmp_path / "new.npz"
    np.savez(prediction, sample_ids=np.array(["id-1", "id-0"]),
             y_true=np.array([1, 0]), y_pred=np.array([1, 0]),
             y_prob=np.array([0.8, 0.2]))
    manifest = {"new": {"42": {"predictions": str(prediction),
                               "predictions_sha256": _sha256(prediction)}}}
    frame = _new_predictions(manifest, 42, np.array(["id-0", "id-1"]), np.array([0, 1]))
    assert frame.id.tolist() == ["id-1", "id-0"]
    with pytest.raises(ValueError, match="Rótulos"):
        _new_predictions(manifest, 42, np.array(["id-0", "id-1"]), np.array([1, 0]))


def test_aggregate_is_paired_resumable_and_detects_tampering(tmp_path, monkeypatch):
    root = tmp_path / "new"
    old_root = tmp_path / "old"
    study = root / "results/bge_v2/v1_transfer/v1"
    study.mkdir(parents=True)
    base = _validation_frame().drop(columns="text_embedded")
    base["predicted_label"] = [0, 1, 1, 1]
    base["probability_scam"] = [0.1, 0.9, 0.8, 0.8]
    manifest = {"validation_count": 4, "validation_parquet_sha256": "data",
                "old_summary_sha256": "old", "new_summary_sha256": "new",
                "max_messages": 100, "threshold": 0.5, "old": {}, "new": {}}
    for seed in SEEDS:
        prediction = tmp_path / f"new-{seed}.npz"
        np.savez(prediction, sample_ids=base.id.to_numpy(dtype=str)[::-1],
                 y_true=base.label.to_numpy()[::-1], y_pred=np.array([1, 0, 1, 0]),
                 y_prob=np.array([0.9, 0.1, 0.8, 0.2]))
        manifest["old"][str(seed)] = {"checkpoint_sha256": "checkpoint"}
        manifest["new"][str(seed)] = {"predictions": str(prediction),
                                      "predictions_sha256": _sha256(prediction)}
        task = study / "tasks" / f"seed-{seed}"
        task.mkdir(parents=True)
        base.to_parquet(task / "predictions.parquet", index=False)
        _atomic_json(task / "metrics.json", {"n": 4})
        _atomic_json(task / "complete.json", {
            "status": "complete", "signature": _task_signature(manifest, seed),
            "checksums": {name: _sha256(task / name)
                          for name in ("predictions.parquet", "metrics.json")},
        })
    _atomic_json(study / "manifest.json", manifest)
    monkeypatch.setattr("machine_learning.bge_v2.v1_transfer._references", lambda *_: manifest)
    result = aggregate(root, old_root)
    assert result["status"] == "complete"
    assert aggregate(root, old_root) == result
    paired = pd.read_parquet(study / "aggregates/predictions.parquet")
    assert len(paired) == 12 and paired.groupby("seed").id.nunique().eq(4).all()
    metrics = pd.read_csv(study / "aggregates/metrics.csv")
    assert metrics[(metrics.cohort_field == "ALL") & (metrics.cohort_value == "ALL")].shape[0] == 6
    with (study / "tasks/seed-42/metrics.json").open("a") as handle:
        handle.write("x")
    with pytest.raises(ValueError, match="Checksum"):
        _complete(study / "tasks/seed-42", _task_signature(manifest, 42))
