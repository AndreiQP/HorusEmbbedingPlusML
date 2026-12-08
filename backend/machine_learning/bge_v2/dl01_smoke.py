"""Independent, node-specific GPU health and pilot inference smoke."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import _atomic_json
from .window_pilot import (
    _cache_subset, _checked_vectors, _root, _study, load_frozen_models,
    validate_prepared,
)


def _smi() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,ecc.errors.uncorrected.volatile.total,"
         "ecc.errors.uncorrected.aggregate.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def run(run_root: Path) -> dict:
    import torch
    from machine_learning.studies.context_block_explainability import (
        _encode_unique, explain_context_sequence,
    )
    from machine_learning.studies.hierarchical_perturbation import load_bge_encoder

    if socket.gethostname().split(".")[0] != "dl-01":
        raise RuntimeError("Smoke deve executar em dl-01")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível")
    root = _root(run_root)
    manifest = validate_prepared(root)
    before = _smi()
    print(f"[dl01-smoke] GPU before: {before}", flush=True)
    if "N/A" not in before and any(
        int(field.strip()) > 0 for line in before.splitlines()
        for field in line.split(",")[1:]
    ):
        raise RuntimeError("GPU com erros ECC não corrigidos antes do smoke")

    device = torch.device("cuda")
    probe = torch.ones((2048, 2048), device=device)
    for _ in range(8):
        probe = probe @ probe
        probe /= 2048
    torch.cuda.synchronize()
    if not torch.isfinite(probe).all().item():
        raise RuntimeError("Multiplicação CUDA produziu valores não finitos")

    metadata = pd.read_parquet(_study(root) / "metadata.parquet", columns=["id", "split", "n_messages", "label"])
    sample = metadata.loc[metadata.split.eq("validation") & metadata.n_messages.ge(4)].sort_values("id").iloc[0]
    sample_id = str(sample.id)
    frame, groups = _cache_subset(root, "speaker_block_4", "validation", [sample_id])
    blocks = groups[sample_id]
    original, neutral = _checked_vectors(frame.loc[sample_id], blocks, sample_id)
    encoder = load_bge_encoder(device=device)
    encoded = _encode_unique(encoder, [blocks[0].text], batch_size=1)[blocks[0].text]
    if encoded.shape != (1024,) or not np.isfinite(encoded).all():
        raise RuntimeError("Codificação BGE inválida")
    model = load_frozen_models(root, device, seeds=(42,))[42]
    tables = explain_context_sequence(
        model=model, encoder=encoder, device=device,
        representation="speaker_block_4", model_mode="frozen_probe",
        seed=42, split="validation", sample_id=sample_id, label=int(sample.label),
        blocks=blocks, original=original, neutral=neutral, include_micro=False,
        top_units=1, max_ngram=2, controls_per_span=1,
    )
    if len(tables["conversation_metrics"]) != 1 or len(tables["unit_effects"]) != len(blocks):
        raise RuntimeError("Inferência ou oclusão incompleta")
    after = _smi()
    print(f"[dl01-smoke] GPU after: {after}", flush=True)
    if after != before:
        raise RuntimeError("Contadores ECC mudaram durante o smoke")
    report = {
        "status": "passed", "node": socket.gethostname(), "gpu": torch.cuda.get_device_name(),
        "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "ecc_before": before,
        "ecc_after": after, "study_hash": manifest["study_hash"], "sample_id": sample_id,
        "units": len(blocks), "bge_dimension": int(encoded.size),
    }
    target = _study(root) / "node_smoke" / f"{os.environ['SLURM_JOB_ID']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(target, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    run(parser.parse_args().run_root)
