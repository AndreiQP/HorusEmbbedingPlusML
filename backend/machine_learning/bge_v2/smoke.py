"""Smoke isolado: vetores prontos, treino curto, inferência e shards de explicabilidade."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .pipeline import SEEDS, _atomic_json, configure


def _sample_parquet(source: Path, target: Path, per_label: int) -> list[str]:
    reader = pq.ParquetFile(source)
    selected = {0: [], 1: []}
    for batch in reader.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            label = int(row["label"])
            if len(selected[label]) < per_label:
                selected[label].append(row)
        if all(len(values) == per_label for values in selected.values()):
            break
    if any(len(values) != per_label for values in selected.values()):
        raise ValueError(f"Smoke sem {per_label} casos por classe: {source}")
    rows = [*selected[0], *selected[1]]
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=reader.schema_arrow), target, compression="zstd")
    return [str(row["id"]) for row in rows]


def run(production_root: Path, *, inside: bool = False) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Smoke exige GPU CUDA")
    production_root = configure(production_root)
    smoke_root = production_root / "smoke"
    complete = smoke_root / "complete.json"
    source_manifest = json.loads((production_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    source_hashes = {name: source_manifest[name]["source_sha256"] for name in ("train", "validation")}
    if complete.is_file():
        previous = json.loads(complete.read_text(encoding="utf-8"))
        if previous.get("source_sha256") == source_hashes and previous.get("status") == "passed":
            return previous
        raise FileExistsError(f"Smoke anterior pertence a outra origem: {complete}")
    if not inside:
        ids = {}
        sample_manifest_path = smoke_root / "dataset_manifest.json"
        sample_manifest = (
            json.loads(sample_manifest_path.read_text(encoding="utf-8"))
            if sample_manifest_path.is_file() else None
        )
        if sample_manifest is not None and any(
            sample_manifest.get(split, {}).get("source_sha256") != source_hashes[split]
            for split in ("train", "validation")
        ):
            raise ValueError("Amostra de smoke pertence a outra versão dos JSONs de origem")
        for split, count in (("train", 24), ("validation", 8)):
            folder = "dataset_train" if split == "train" else "dataset_validation"
            relative = f"datasets/{folder}/processed/messages_transformer/bge_chunks.parquet"
            sampled = smoke_root / relative
            if sample_manifest is not None:
                if not sampled.is_file() or sample_manifest[split].get("records") != 2 * count:
                    raise ValueError(f"Amostra de smoke incompleta: {sampled}")
                labels = pq.read_table(sampled, columns=["label"]).column("label").to_pylist()
                if labels.count(0) != count or labels.count(1) != count:
                    raise ValueError(f"Classes da amostra de smoke desalinhadas: {sampled}")
                ids[split] = pq.read_table(sampled, columns=["id"]).column("id").to_pylist()
            else:
                if sampled.exists():
                    raise FileExistsError(f"Amostra sem manifesto; inspecione antes de sobrescrever: {sampled}")
                ids[split] = _sample_parquet(production_root / relative, sampled, count)
        if sample_manifest is None:
            _atomic_json(sample_manifest_path, {
                split: {"records": len(sample_ids), "source_sha256": source_hashes[split]}
                for split, sample_ids in ids.items()
            })
        environment = os.environ.copy()
        environment["HORUS_BGE_V2_ROOT"] = str(smoke_root)
        environment["HORUS_DATASETS_ROOT"] = str(smoke_root / "datasets")
        environment["HORUS_EXPERIMENT_ROOT"] = str(smoke_root / "results")
        subprocess.run(
            [sys.executable, "-m", "machine_learning.bge_v2.smoke", "--run-root",
             str(production_root), "--inside"],
            env=environment, check=True,
        )
        return json.loads(complete.read_text(encoding="utf-8"))
    ids = {split: pd.read_parquet(
        smoke_root / "datasets" / folder / "processed/messages_transformer/bge_chunks.parquet",
        columns=["id"],
    ).id.tolist() for split, folder in (("train", "dataset_train"), ("validation", "dataset_validation"))}
    configure(smoke_root)
    os.environ["HORUS_BGE_V2_SMOKE_EPOCHS"] = "1"

    from machine_learning.cache import ModelCache, _run_id
    from machine_learning.transformer.runner import train_transformer
    from machine_learning.studies.manifest import select_study_finalists
    from machine_learning.studies.explainability import (
        extract_transformer_head_attention, analyze_transformer_head_ablation,
        build_transformer_explainability_report,
    )
    from machine_learning.studies.hierarchical_global import (
        build_global_inventory, run_global_shard, run_saturation_shard,
    )
    from machine_learning.studies.context_block_explainability import (
        build_context_embedding_cache, train_context_transformer,
        run_context_explanation_shard,
    )
    from machine_learning.studies.hierarchical_perturbation import load_bge_encoder

    seed_rows = []
    for seed in SEEDS:
        result = train_transformer(
            embedding="bge", num_epochs=1, lr=1e-6, batch_size=8,
            num_heads=2, num_layers=1, hidden_dim=128, dropout=0.1,
            seed=seed, split_seed=42, patience=1, scheduler_patience=1,
            mixed_precision=True,
        )
        run_id = _run_id(result.config)
        metrics = ModelCache.load_metrics("transformer", run_id)
        seed_rows.append({"seed": seed, "run_id": run_id,
                          "test": metrics["test"], "validation": metrics["val"]})
    config = dict(result.config)
    config["max_epochs"] = 1
    _atomic_json(smoke_root / "results/transformer/finalists/bge/summary.json", {
        "protocol_version": 3, "embedding": "bge", "configuration": config,
        "seeds": seed_rows,
    })
    select_study_finalists("transformer", strict=True)
    extract_transformer_head_attention(split="test_internal", seed=42, embedding="bge")
    analyze_transformer_head_ablation(split="test_internal", seed=42, embedding="bge")
    build_transformer_explainability_report()

    encoder = load_bge_encoder(device="cuda")
    vectors = np.asarray(encoder.encode(["Unknown: contexto de teste\nSuspect: texto perturbado", "Unknown:"]), dtype=np.float32)
    if vectors.shape != (2, 1024) or not np.isfinite(vectors).all():
        raise ValueError("Codificação contextual BGE inválida no smoke")
    del encoder

    checkpoint_root = smoke_root / "results/transformer"
    hierarchy = smoke_root / "results/transformer/studies/hierarchical_explainability"
    context = hierarchy / "context_blocks"
    inventory = build_global_inventory(splits=("test_internal",), output_root=hierarchy,
                                       checkpoint_root=checkpoint_root)
    shard_count = int(len(inventory))
    if shard_count < 1:
        raise ValueError("Inventário smoke vazio")
    global_shard = run_global_shard(
        split="test_internal", shard_index=0, shard_count=shard_count,
        seeds=(42, 52, 62), top_messages=1, max_ngram=1,
        top_spans_per_message=1, controls_per_span=1,
        device=torch.device("cuda"), output_root=hierarchy,
        checkpoint_root=checkpoint_root,
    )
    saturation_shard = run_saturation_shard(
        split="test_internal", shard_index=0, shard_count=shard_count,
        device=torch.device("cuda"), output_root=hierarchy,
        checkpoint_root=checkpoint_root,
    )
    build_context_embedding_cache(
        output_root=context, representations=("canonical_message", "chronological_window_4"),
        source_splits=("train", "validation"), device="cuda",
    )
    for seed in SEEDS:
        train_context_transformer("chronological_window_4", seed, output_root=context)
    context_shards = []
    for representation, mode in (("canonical_message", "frozen_probe"),
                                 ("chronological_window_4", "retrained")):
        context_shards.append(run_context_explanation_shard(
            split="test_internal", representation=representation, model_mode=mode,
            shard_index=0, shard_count=shard_count, output_root=context,
            device=torch.device("cuda"), checkpoint_root=checkpoint_root,
        ))

    aggregate_rows = []
    for study, directory in (("hierarchical", global_shard), ("saturation", saturation_shard),
                             ("context_canonical", context_shards[0]),
                             ("context_retrained", context_shards[1])):
        complete_path = directory / "complete.json"
        if not complete_path.is_file():
            raise FileNotFoundError(complete_path)
        meta = json.loads(complete_path.read_text(encoding="utf-8"))
        tables = []
        for path in directory.glob("*.parquet"):
            if path.stat().st_size == 0:
                raise ValueError(f"Shard vazio: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = meta.get("checksums", {}).get(path.name)
            if expected and expected != digest:
                raise ValueError(f"Checksum inválido: {path}")
            tables.append({"file": path.name, "rows": len(pd.read_parquet(path)), "sha256": digest})
        if not tables:
            raise ValueError(f"Shard sem tabelas: {directory}")
        aggregate_rows.append({"study": study, "tables": tables})
    report = {"status": "passed", "source_sha256": source_hashes,
              "train_records": len(ids["train"]), "validation_records": len(ids["validation"]),
              "split_counts": {"test_internal": shard_count},
              "seeds": list(SEEDS), "encoded_contexts": 2,
              "aggregate": aggregate_rows}
    _atomic_json(complete, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    print(json.dumps(run(args.run_root, inside=args.inside), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
