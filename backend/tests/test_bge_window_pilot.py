import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from machine_learning.bge_v2.window_pilot import (
    _checked_vectors, _complete, _digest, _observed, _selected_ids, _sha256,
    _task_spec, _weighted_metrics, select_internal_sample, speaker_blocks,
    verify_full_coverage, load_frozen_models, REPRESENTATIONS, SEEDS,
)
from machine_learning.bge_v2.window_pilot_compare import _paired_table
from machine_learning.bge_v2.window_pilot_notebook import read_pilot_cache
from machine_learning.studies.context_block_explainability import build_context_blocks


def test_speaker_blocks_interleaved_and_partial():
    messages = [f"{speaker}: turn {index}" for index, speaker in enumerate(
        ["Innocent", "Suspect"] * 9 + ["Unknown"] * 2)]
    blocks4 = speaker_blocks("\x1e".join(messages), 4)
    blocks8 = speaker_blocks("\x1e".join(messages), 8)
    assert [block.message_model_indices for block in blocks4[:2]] == [
        (0, 2, 4, 6), (1, 3, 5, 7)]
    assert all(len(set(block.speakers)) == 1 for block in blocks4 + blocks8)
    assert sorted(index for block in blocks8 for index in block.message_original_indices) == list(range(20))
    assert [(block.speakers[0], len(block.message_model_indices)) for block in blocks8] == [
        ("Innocent", 8), ("Suspect", 8), ("Innocent", 1), ("Suspect", 1), ("Unknown", 2)]
    assert blocks8[-1].is_partial
    assert [block.to_record() for block in blocks4] == [
        block.to_record() for block in build_context_blocks("\x1e".join(messages), "speaker_block_4")]


def test_speaker_blocks_keep_last_hundred_original_indices():
    text = "\x1e".join(f"Suspect: turn {index}" for index in range(102))
    blocks = speaker_blocks(text, 8)
    indices = [value for block in blocks for value in block.message_original_indices]
    assert indices == list(range(2, 102))
    assert len(blocks) == 13 and blocks[-1].is_partial


def test_source_sampling_reproducible_without_class_quotas():
    frame = pd.DataFrame([
        {"id": f"{source}-{index}", "dataset_origin": source,
         "label": int(index % 3 == 0), "category": "Unknown" if index % 4 else "family"}
        for source in ("a", "b") for index in range(20)
    ])
    quotas = {"a": 7, "b": 9}
    first = select_internal_sample(frame, quotas)
    second = select_internal_sample(frame.sample(frac=1, random_state=9), quotas)
    assert first.id.tolist() == second.id.tolist()
    assert first.dataset_origin.value_counts().to_dict() == quotas
    manifest = {"selected_ids": first.id.tolist(), "external_ids": ["external-1"]}
    assert set(_selected_ids(manifest, "test_internal", 0, 3)
               + _selected_ids(manifest, "test_internal", 1, 3)
               + _selected_ids(manifest, "test_internal", 2, 3)) == set(first.id)
    assert _task_spec(0, 8) == ("speaker_block_4", "test_internal", 0)
    assert _task_spec(63, 8) == ("chronological_window_8", "validation", 7)
    metadata = first.assign(split="test_internal", subcategory="Unknown", scenario="Unknown")
    distribution = _observed(metadata)
    assert distribution[distribution.field.eq("label")]["count"].sum() == len(first)
    assert "Unknown" in set(distribution.value)


def test_resume_marker_requires_matching_checksum(tmp_path):
    folder = tmp_path / "shard-000"
    folder.mkdir()
    pd.DataFrame({"sample_id": ["a"], "value": [1]}).to_parquet(folder / "data.parquet")
    marker = {"status": "complete", "signature": _digest(["study", 42]),
              "checksums": {"data.parquet": _sha256(folder / "data.parquet")}}
    (folder / "complete.json").write_text(json.dumps(marker), encoding="utf-8")
    assert _complete(folder, marker["signature"], ("data",))
    with pytest.raises(ValueError, match="incompatível"):
        _complete(folder, "other-study", ("data",))
    pd.DataFrame({"sample_id": ["b"], "value": [2]}).to_parquet(folder / "data.parquet")
    with pytest.raises(ValueError, match="Checksum"):
        _complete(folder, marker["signature"], ("data",))


def test_vector_alignment_and_finiteness():
    class Row:
        embeddings = json.dumps([[0.1] * 1024])
        neutral_embeddings = json.dumps([[0.0] * 1024])
    blocks = speaker_blocks("Suspect: hello", 8)
    original, neutral = _checked_vectors(Row(), blocks, "sample-1")
    assert original.shape == neutral.shape == (1, 1024)
    with pytest.raises(ValueError, match="desalinhados"):
        _checked_vectors(Row(), blocks + blocks, "sample-1")
    Row.embeddings = json.dumps([[float("nan")] * 1024])
    with pytest.raises(ValueError, match="não finitos"):
        _checked_vectors(Row(), blocks, "sample-1")


def test_frozen_checkpoints_move_to_inference_device(monkeypatch, tmp_path):
    from machine_learning.studies import hierarchical_perturbation

    class FakeModel:
        def __init__(self):
            self.device = None
            self.evaluating = False

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.evaluating = True
            return self

    calls = []
    def fake_load(*, seed, device, checkpoint_root):
        calls.append((seed, device, checkpoint_root))
        return FakeModel(), {}

    monkeypatch.setattr(hierarchical_perturbation, "load_bge_finalist_model", fake_load)
    models = load_frozen_models(tmp_path, "cuda:0", seeds=(42, 52, 62))
    assert set(models) == {42, 52, 62}
    assert all(model.device == "cuda:0" and model.evaluating for model in models.values())
    assert all(path == tmp_path / "results/transformer" for _, _, path in calls)


def test_paired_effect_comparison_and_undefined_metrics(tmp_path):
    keys = {"sample_id": ["x"], "split": ["validation"],
            "representation": ["speaker_block_4"], "model_mode": ["frozen_probe"],
            "seed": [42], "label": [1], "predicted_label": [1],
            "baseline_logit": [2.0], "baseline_probability_scam": [0.88]}
    pilot = tmp_path / "pilot.parquet"
    full = tmp_path / "full.parquet"
    pd.DataFrame(keys).to_parquet(pilot)
    pd.DataFrame(keys).to_parquet(full)
    result = _paired_table(pilot, full, "conversation_metrics", "speaker_block_4", "validation", ["x"])
    assert result["pilot_rows"] == 1 and sum(v for k, v in result.items() if k.startswith("mismatch_")) == 0
    changed = dict(keys, baseline_logit=[2.5])
    pd.DataFrame(changed).to_parquet(full)
    result = _paired_table(pilot, full, "conversation_metrics", "speaker_block_4", "validation", ["x"])
    assert result["mismatch_baseline_logit"] == 1
    metric = _weighted_metrics(pd.DataFrame({"label": [1, 1], "predicted_label": [1, 0],
                                             "baseline_probability_scam": [0.9, 0.4]}), np.ones(2))
    assert np.isnan(metric["pr_auc"]) and metric["undefined_single_class"]


def test_notebook_cache_absent_partial_and_complete(tmp_path):
    assert read_pilot_cache(tmp_path)["status"] == "absent"
    study = tmp_path / "results/bge_v2/window_pilot/v1"
    aggregate = study / "aggregates"
    aggregate.mkdir(parents=True)
    (study / "manifest.json").write_text(json.dumps({"study_hash": "fixture"}), encoding="utf-8")
    assert read_pilot_cache(tmp_path)["status"] == "partial"
    (aggregate / "progress.json").write_text(json.dumps({"study_hash": "fixture",
        "status": "partial", "macro_completed": 2, "macro_total": 64,
        "macro_missing_indices": list(range(2, 64))}), encoding="utf-8")
    pd.DataFrame({"field": ["category"], "value": ["Unknown"], "count": [1]}).to_csv(
        aggregate / "observed_metadata.csv", index=False)
    partial = read_pilot_cache(tmp_path)
    assert partial["progress"]["macro_completed"] == 2
    assert partial["tables"]["observed_metadata"].iloc[0]["value"] == "Unknown"
    marker = {"status": "complete", "study_hash": "fixture",
              "checksums": {"observed_metadata.csv": _sha256(aggregate / "observed_metadata.csv")}}
    (aggregate / "complete.json").write_text(json.dumps(marker), encoding="utf-8")
    assert read_pilot_cache(tmp_path)["status"] == "complete"
    (aggregate / "observed_metadata.csv").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum"):
        read_pilot_cache(tmp_path)


def test_complete_external_coverage_requires_5257_distinct_ids():
    manifest = {"selected_ids": ["internal-a", "internal-b"],
                "external_ids": [f"external-{index}" for index in range(5257)]}
    rows = [{"sample_id": sample_id, "split": split,
             "representation": rep, "seed": seed}
            for split, ids in (("test_internal", manifest["selected_ids"]),
                               ("validation", manifest["external_ids"]))
            for rep in REPRESENTATIONS for seed in SEEDS for sample_id in ids]
    frame = pd.DataFrame(rows)
    verify_full_coverage(frame, manifest)
    damaged = frame.drop(frame[(frame.split.eq("validation"))
                               & (frame.representation.eq("speaker_block_8"))
                               & (frame.seed.eq(52))].index[0])
    with pytest.raises(ValueError, match="Cobertura incompleta"):
        verify_full_coverage(damaged, manifest)


def test_notebook_pilot_cells_run_with_absent_cache(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/bge_explainability.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    def run_cells():
        scope = {"REPO_ROOT": notebook.parents[2], "BGE_RUN_ROOT": tmp_path,
                 "pd": pd, "np": np, "display": lambda *args: None,
                 "Markdown": lambda text: text}
        for cell in cells:
            if cell["cell_type"] == "code" and cell.get("id", "").startswith("bgepilot-"):
                exec("".join(cell["source"]), scope)
        return scope["PILOT"]["status"]
    assert run_cells() == "absent"
    study = tmp_path / "results/bge_v2/window_pilot/v1"
    aggregate = study / "aggregates"
    aggregate.mkdir(parents=True)
    (study / "manifest.json").write_text(json.dumps({"study_hash": "fixture"}), encoding="utf-8")
    assert run_cells() == "partial"
    (aggregate / "complete.json").write_text(json.dumps({
        "status": "complete", "study_hash": "fixture", "checksums": {},
    }), encoding="utf-8")
    assert run_cells() == "complete"
