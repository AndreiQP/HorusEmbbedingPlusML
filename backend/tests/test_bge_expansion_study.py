from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from machine_learning.bge_v2 import expansion_study as study
from machine_learning.studies.common import sha256_file


def test_context_cache_batches_conversations_and_preserves_ids(tmp_path, monkeypatch):
    records = 130
    monkeypatch.setitem(study.COUNTS, "train", records)
    source = study._source_path(tmp_path, "train")
    source.parent.mkdir(parents=True)
    pd.DataFrame({"id": [f"id-{i}" for i in range(records)],
                  "label": [i % 2 for i in range(records)]}).to_parquet(source, index=False)
    source.with_suffix(".manifest.json").write_text(json.dumps({
        "records": records, "parquet_sha256": sha256_file(source)}))
    frame = pd.DataFrame({
        "sample_id": [f"id-{i}" for i in range(records)],
        "label": [i % 2 for i in range(records)],
        "text": [f"\x1eSuspect: phrase {i}\x1eInnocent: answer {i}" for i in range(records)],
    })
    monkeypatch.setattr(study, "load_source_frame", lambda _: frame)
    monkeypatch.setattr(study, "load_bge_encoder", lambda **_: object())
    batches = []

    def encode(_, texts, batch_size):
        batches.append(len(texts))
        return {text: np.ones(1024, dtype=np.float32) for text in texts}

    monkeypatch.setattr(study, "_encode_unique", encode)
    path = study.cache_shard(tmp_path, "chronological_window_4", "train", 0, 1)
    cached = pd.read_parquet(path)
    assert cached.sample_id.tolist() == frame.sample_id.tolist()
    assert len(batches) == 3
    assert sum(batches) == records
    assert study.cache_shard(tmp_path, "chronological_window_4", "train", 0, 1) == path
