import json

import numpy as np
import pandas as pd
import pytest

from machine_learning.bge_v2.dataset import convert_split, prepare
from machine_learning.bge_v2.pipeline import split_audit, stage_configs
from machine_learning.bge_v2.cohorts import _summarize
from machine_learning.bge_v2.smoke import _sample_parquet
from machine_learning.studies.context_block_explainability import build_context_blocks
from machine_learning.studies.hierarchical_perturbation import parse_conversation


def sample(index, label, turns=2, parent=None):
    return {
        "id": f"sample-{index}", "label": label, "dataset_origin": "fixture",
        "semantic_origin": "synthetic", "origin": "original_dataset",
        "parent_id": parent, "n_messages": turns,
        "metadata": {"category": "family-a" if index % 2 else "family-b", "quality_status": "accepted"},
        "messages": [
            {"message_id": f"sample-{index}:{turn}",
             "person": "Unknown" if turn == 0 else "Suspect",
             "message_text": f"message {turn}",
             "message_embedding": np.full(1024, (index + turn + 1) / 100, dtype=np.float32).tolist()}
            for turn in range(turns)
        ],
    }


def test_adapter_split_and_metadata(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.json").write_text(json.dumps([sample(i, i % 2, 101 if i == 0 else 2,
                                                        "related" if i in (1, 2) else None)
                                                 for i in range(40)]), encoding="utf-8")
    (source / "validation.json").write_text(json.dumps([sample(i + 100, i % 2) for i in range(10)]), encoding="utf-8")
    root = tmp_path / "run"
    first_manifest = prepare(source, root, expected_counts={"train": 40, "validation": 10})
    assert prepare(source, root, expected_counts={"train": 40, "validation": 10}) == first_manifest
    train = pd.read_parquet(root / "datasets/dataset_train/processed/messages_transformer/bge_chunks.parquet")
    assert len(train) == 40
    smoke_path = tmp_path / "sample.parquet"
    smoke_ids = _sample_parquet(
        root / "datasets/dataset_train/processed/messages_transformer/bge_chunks.parquet",
        smoke_path, per_label=3,
    )
    assert len(smoke_ids) == 6
    assert pd.read_parquet(smoke_path).label.value_counts().to_dict() == {0: 3, 1: 3}
    assert len(train.loc[0, "text_embedded"]) == 101
    assert train.loc[0, "text_embedded"][0].shape == (1024,)
    assert train.loc[0, "category"] == "family-b"
    assert json.loads(train.loc[0, "record_metadata_json"])["dataset_origin"] == "fixture"
    assert len(json.loads(train.loc[0, "messages_metadata_json"])) == 101
    assert train.loc[0, "message_ids"][0] == "sample-0:0"
    assert len(parse_conversation(train.loc[0, "text"], max_turns=None)) == 101
    assert len(parse_conversation(train.loc[0, "text"])) == 100
    assert len(build_context_blocks(train.loc[0, "text"], "canonical_message")) == 100
    assert build_context_blocks(train.loc[1, "text"], "speaker_block_4")[0].speakers == ("Unknown",)
    monkeypatch.setenv("HORUS_BGE_V2_ROOT", str(root))
    monkeypatch.setenv("HORUS_DATASETS_ROOT", str(root / "datasets"))
    monkeypatch.setenv("HORUS_EXPERIMENT_ROOT", str(root / "results"))
    # data.py mantém o caminho em constante de módulo; no job o ambiente é definido antes do import.
    import machine_learning.data as data
    monkeypatch.setattr(data, "_DATASETS_ROOT", str(root / "datasets"))
    monkeypatch.setattr(data, "_BACKEND_DIR", str(root))
    report = split_audit(root)
    assert report["counts"] == {"train": 28, "internal_validation": 4,
                                 "test_internal": 8, "validation_external": 10}
    assert sum(report["distributions"]["train"]["label"].values()) == 28
    assert report["over_100_turns"]["validation_external"] == 0


def test_single_message_with_speaker_marker_inside_content(tmp_path):
    record = sample(1, 1, turns=1)
    record["messages"][0]["message_id"] = 0
    record["messages"][0]["message_text"] = "text says Suspect: quoted content"
    source = tmp_path / "input.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    target = tmp_path / "output.parquet"
    convert_split(source, target, expected_count=1)
    frame = pd.read_parquet(target)
    assert frame.loc[0, "message_ids"][0] == "0"
    assert json.loads(frame.loc[0, "message_ids_json"]) == [0]
    turns = parse_conversation(frame.loc[0, "text"], max_turns=None)
    assert len(turns) == 1
    assert turns[0].text == "Unknown: text says Suspect: quoted content"


def test_search_grids_and_metadata_cohorts(tmp_path):
    assert len(stage_configs(tmp_path, "architecture")) == 12
    root = tmp_path / "results/transformer/search/bge"
    root.mkdir(parents=True)
    architecture = {"num_heads": 4, "num_layers": 2}
    (root / "architecture.json").write_text(json.dumps({"winner": {"config": architecture}}), encoding="utf-8")
    assert len(stage_configs(tmp_path, "capacity")) == 18
    capacity = {**architecture, "hidden_dim": 256, "dropout": 0.2, "batch_size": 16}
    (root / "capacity.json").write_text(json.dumps({"winner": {"config": capacity}}), encoding="utf-8")
    assert len(stage_configs(tmp_path, "optimizer")) == 3
    metadata = pd.DataFrame({
        "split": ["validation", "validation"], "sample_id": ["one", "two"],
        "dataset_origin": ["source-a", "source-b"], "semantic_origin": ["real", "synthetic"],
        "origin": ["original_dataset"] * 2, "quality_status": ["accepted"] * 2,
        "category": ["family-a", "family-b"], "content_type": ["conversation"] * 2,
        "subcategory": ["Unknown"] * 2, "scenario": ["Unknown"] * 2,
        "interaction_type": ["human_human"] * 2, "auxiliary": [False] * 2,
        "training_eligible": [True] * 2, "label": [0, 1], "parent_id": [None] * 2,
    })
    frame = pd.DataFrame({"split": ["validation"] * 2, "sample_id": ["one", "two"],
                          "delta_logit": [0.1, 0.3]})
    report = _summarize("turn_occlusion", frame, metadata, tmp_path / "cohorts")
    assert report["unique_ids"] == 2
    cohorts = pd.read_csv(report["path"])
    assert set(cohorts.loc[cohorts.cohort_field.eq("category"), "cohort"]) == {"family-a", "family-b"}


def test_canonical_cache_reuses_message_vectors(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text(json.dumps([sample(1, 1, turns=2)]), encoding="utf-8")
    run_root = tmp_path / "run"
    parquet = run_root / "datasets/dataset_train/processed/messages_transformer/bge_chunks.parquet"
    convert_split(source, parquet, expected_count=1)
    monkeypatch.setenv("HORUS_BGE_V2_ROOT", str(run_root))
    monkeypatch.setenv("HORUS_DATASETS_ROOT", str(run_root / "datasets"))

    class FakeEncoder:
        def __init__(self):
            self.seen = []

        def encode(self, texts, **kwargs):
            self.seen.extend(texts)
            return np.ones((len(texts), 1024), dtype=np.float32)

    encoder = FakeEncoder()
    import machine_learning.studies.context_block_explainability as context
    monkeypatch.setattr(context, "load_bge_encoder", lambda **kwargs: encoder)
    output = tmp_path / "context"
    context.build_context_embedding_cache(
        output_root=output, representations=("canonical_message",), source_splits=("train",),
    )
    assert encoder.seen == ["Unknown:", "Suspect:"]
    sequences, _, _, _, _ = context.load_context_cache("canonical_message", "train", output_root=output)
    original = pd.read_parquet(parquet).loc[0, "text_embedded"]
    assert np.allclose(sequences[0], np.stack([np.asarray(vector, dtype=np.float32) for vector in original]))


@pytest.mark.parametrize("fault", ["missing", "dimension", "nan", "count"])
def test_adapter_fails_with_record_id(tmp_path, fault):
    record = sample(7, 1)
    if fault == "missing":
        del record["messages"][0]["message_embedding"]
    elif fault == "dimension":
        record["messages"][0]["message_embedding"] = [0.1] * 1023
    elif fault == "nan":
        record["messages"][0]["message_embedding"][0] = float("nan")
    else:
        record["n_messages"] = 3
    source = tmp_path / "input.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    target = tmp_path / "output.parquet"
    with pytest.raises(ValueError, match="sample-7"):
        convert_split(source, target, expected_count=1)
    assert not target.exists()
