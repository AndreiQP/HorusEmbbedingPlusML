"""Treino BGE com expansão: caches contextuais retomáveis e avaliação por fonte."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from machine_learning.evaluation import compute_metrics
from machine_learning.studies.common import atomic_json, sha256_file
from machine_learning.studies.context_block_explainability import (
    _atomic_parquet, _encode_unique, build_context_blocks, load_source_frame,
    train_context_transformer,
)
from machine_learning.studies.hierarchical_perturbation import load_bge_encoder

REPRESENTATIONS = ("canonical_message",) + tuple(
    f"chronological_window_{n}" for n in range(4, 9)
) + tuple(f"speaker_block_{n}" for n in range(4, 9))
SEEDS = (42, 52, 62)
COUNTS = {"train": 51913, "validation": 5257}


def _paths(run_root: Path, representation: str, split: str, shard: int) -> tuple[Path, Path]:
    base = run_root / "results/expansion_study/cache" / representation / split
    path = base / f"shard-{shard:03d}.parquet"
    return path, path.with_suffix(".json")


def _source_path(run_root: Path, split: str) -> Path:
    name = "dataset_train" if split == "train" else "dataset_validation"
    return run_root / "datasets" / name / "processed/messages_transformer/bge_chunks.parquet"


def _source_hash(run_root: Path, split: str) -> str:
    source = _source_path(run_root, split)
    manifest = json.loads(source.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if manifest["records"] != COUNTS[split] or not source.is_file():
        raise ValueError(f"Dataset de {split} divergente")
    return manifest["parquet_sha256"]


def _selected(sample_id: str, shard: int, shards: int) -> bool:
    return int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:8], "big") % shards == shard


def cache_shard(run_root: Path, representation: str, split: str, shard: int, shards: int) -> Path:
    if representation not in REPRESENTATIONS or split not in COUNTS or not 0 <= shard < shards:
        raise ValueError("Representação, split ou shard inválido")
    source_hash = _source_hash(run_root, split)
    path, manifest_path = _paths(run_root, representation, split, shard)
    if path.exists() and manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("complete") is True and previous.get("source_sha256") == source_hash
                and previous.get("representation") == representation and previous.get("shards") == shards
                and previous.get("sha256") == sha256_file(path)):
            return path
        raise ValueError(f"Cache divergente; não sobrescrever: {path}")
    if path.exists() or manifest_path.exists():
        for existing in (path, manifest_path):
            if existing.exists():
                orphan = existing.with_name(existing.name + ".incomplete")
                if orphan.exists():
                    raise ValueError(f"Saída incompleta anterior exige inspeção: {orphan}")
                existing.rename(orphan)
    rows = []
    if representation == "canonical_message":
        source = pq.ParquetFile(_source_path(run_root, split))
        for batch in source.iter_batches(batch_size=64, columns=["id", "label", "text_embedded"]):
            for record in batch.to_pylist():
                sample_id = str(record["id"])
                if not _selected(sample_id, shard, shards):
                    continue
                vectors = np.asarray(record["text_embedded"], dtype=np.float32)[-100:]
                if vectors.ndim != 2 or vectors.shape[1] != 1024 or not np.isfinite(vectors).all():
                    raise ValueError(f"Vetor canônico inválido: {sample_id}")
                rows.append({"sample_id": sample_id, "label": int(record["label"]),
                             "embeddings": json.dumps(vectors.tolist(), separators=(",", ":")),
                             "neutral_embeddings": "[]"})
    else:
        os.environ["HORUS_DATASETS_ROOT"] = str(run_root / "datasets")
        os.environ["HORUS_BGE_V2_ROOT"] = str(run_root)
        frame = load_source_frame(split)
        frame = frame[frame.sample_id.map(lambda value: _selected(str(value), shard, shards))]
        encoder = load_bge_encoder(device="cuda")
        pending = []

        def flush_pending() -> None:
            if not pending:
                return
            texts = [block.text for _, blocks in pending for block in blocks]
            lookup = _encode_unique(encoder, texts, batch_size=32)
            for record, blocks in pending:
                vectors = np.stack([lookup[block.text] for block in blocks])
                rows.append({"sample_id": str(record.sample_id), "label": int(record.label),
                             "embeddings": json.dumps(vectors.tolist(), separators=(",", ":")),
                             "neutral_embeddings": "[]"})
            pending.clear()

        for record in frame.itertuples(index=False):
            pending.append((record, build_context_blocks(record.text, representation)))
            if len(pending) >= 64:
                flush_pending()
        flush_pending()
    _atomic_parquet(path, pd.DataFrame(rows, columns=[
        "sample_id", "label", "embeddings", "neutral_embeddings"]))
    atomic_json(manifest_path, {"complete": True, "representation": representation,
                                "split": split, "shard": shard, "shards": shards,
                                "records": len(rows), "source_sha256": source_hash,
                                "sha256": sha256_file(path)})
    return path


def collect_cache(run_root: Path, representation: str, split: str, shards: int) -> Path:
    source_hash = _source_hash(run_root, split)
    base = run_root / "results/expansion_study"
    output = base / "cache" / representation / f"{split}.parquet"
    if output.exists():
        manifest_path = output.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"Cache agregado sem manifesto: {output}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("complete") is not True or previous.get("source_sha256") != source_hash
                or previous.get("shards") != shards or previous.get("sha256") != sha256_file(output)):
            raise ValueError(f"Cache agregado divergente: {output}")
        return output
    source_rows = pd.read_parquet(_source_path(run_root, split), columns=["id", "label"])
    expected_labels = dict(zip(source_rows.id.astype(str), source_rows.label.astype(int)))
    expected = set(expected_labels)
    if len(expected) != COUNTS[split]:
        raise ValueError("IDs de origem duplicados")
    seen = set()
    writer = None
    temporary = output.with_suffix(".partial.parquet")
    try:
        for shard in range(shards):
            path, manifest_path = _paths(run_root, representation, split, shard)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("complete") is not True or manifest.get("shards") != shards
                    or manifest.get("source_sha256") != source_hash
                    or manifest.get("sha256") != sha256_file(path)):
                raise ValueError(f"Shard inválido: {path}")
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=256):
                ids = batch.column(batch.schema.get_field_index("sample_id")).to_pylist()
                labels = batch.column(batch.schema.get_field_index("label")).to_pylist()
                if any(i in seen for i in ids):
                    raise ValueError(f"ID duplicado em {path}")
                if any(expected_labels.get(i) != label for i, label in zip(ids, labels)):
                    raise ValueError(f"ID/rótulo desalinhado em {path}")
                seen.update(ids)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, batch.schema, compression="zstd")
                writer.write_batch(batch)
        if seen != expected:
            raise ValueError(f"Cobertura {split}: faltam {len(expected - seen)}, sobram {len(seen - expected)}")
        writer.close()
        writer = None
        temporary.replace(output)
        atomic_json(output.with_suffix(".manifest.json"), {
            "complete": True, "records": len(seen), "shards": shards,
            "source_sha256": source_hash, "sha256": sha256_file(output)})
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return output


def train(run_root: Path, representation: str, seed: int, winner: Path) -> Path:
    if representation not in REPRESENTATIONS or seed not in SEEDS:
        raise ValueError("Modelo ou seed inválido")
    os.environ["HORUS_EXPANSION_STUDY"] = "1"
    os.environ["HORUS_BGE_V2_ROOT"] = str(run_root)
    os.environ["HORUS_DATASETS_ROOT"] = str(run_root / "datasets")
    os.environ["HORUS_EXPERIMENT_ROOT"] = str(run_root / "results")
    os.environ["HORUS_BGE_WINNER_CONFIG_PATH"] = str(winner)
    destination = run_root / "results/expansion_study/models" / representation / f"seed-{seed}"
    complete = destination / "complete.json"
    if complete.is_file():
        previous = json.loads(complete.read_text(encoding="utf-8"))
        if (len(previous.get("checksums", {})) == 4
                and all((destination / name).is_file() and sha256_file(destination / name) == digest
                        for name, digest in previous["checksums"].items())
                and previous.get("winner_sha256") == sha256_file(winner)):
            return destination
        raise ValueError(f"Checkpoint concluído divergente: {destination}")
    result = train_context_transformer(representation, seed,
        output_root=run_root / "results/expansion_study")
    names = ("model.pth", "metrics.json", "predictions_test_internal.parquet",
             "predictions_validation.parquet")
    atomic_json(complete, {"winner_sha256": sha256_file(winner),
                           "checksums": {name: sha256_file(destination / name) for name in names}})
    return result


def smoke(run_root: Path, winner: Path, train_shards: int = 16,
          validation_shards: int = 4) -> Path:
    """Exercita BGE, split, treino curto e inferência sem criar checkpoint final."""
    representation = "chronological_window_4"
    _source_hash(run_root, "train")
    _source_hash(run_root, "validation")
    if not winner.is_file():
        raise FileNotFoundError(winner)
    train_path = cache_shard(run_root, representation, "train", 0, train_shards)
    validation_path = cache_shard(run_root, representation, "validation", 0,
                                  validation_shards)
    smoke_root = run_root / "results/expansion_study/smoke"
    marker = smoke_root / "complete.json"
    inputs = {"train": sha256_file(train_path), "validation": sha256_file(validation_path),
              "winner": sha256_file(winner)}
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        model = smoke_root / "models" / representation / "seed-42"
        if (previous.get("status") == "passed" and previous.get("inputs_sha256") == inputs
                and previous.get("external_predictions") == 16
                and previous.get("model_sha256") == sha256_file(model / "model.pth")
                and previous.get("predictions_sha256") == sha256_file(
                    model / "predictions_validation.parquet")):
            job_id = os.environ.get("SLURM_JOB_ID")
            if job_id and previous.get("slurm_job_id") != job_id:
                atomic_json(marker, {**previous, "slurm_job_id": job_id})
            return marker
        raise ValueError(f"Smoke concluído divergente: {marker}")
    for split, path, per_class in (("train", train_path, 40),
                                   ("validation", validation_path, 8)):
        frame = pd.read_parquet(path)
        subset = frame.groupby("label", group_keys=False).head(per_class)
        if set(subset.label) != {0, 1} or len(subset) < 2 * per_class:
            raise ValueError(f"Amostra smoke sem ambas as classes: {split}")
        _atomic_parquet(smoke_root / "cache" / representation / f"{split}.parquet", subset)
    os.environ["HORUS_BGE_V2_ROOT"] = str(run_root)
    os.environ["HORUS_EXPANSION_STUDY"] = "1"
    os.environ["HORUS_BGE_WINNER_CONFIG_PATH"] = str(winner)
    os.environ["HORUS_EXPERIMENT_ROOT"] = str(smoke_root / "results")
    os.environ["HORUS_BGE_V2_SMOKE_EPOCHS"] = "1"
    model = train_context_transformer(representation, 42, output_root=smoke_root)
    predictions = pd.read_parquet(model / "predictions_validation.parquet")
    metrics = json.loads((model / "metrics.json").read_text(encoding="utf-8"))
    if (len(predictions) != 16 or predictions.sample_id.nunique() != 16
            or not predictions.probability_scam.between(0, 1).all()
            or "validation" not in metrics.get("metrics", {})):
        raise ValueError("Inferência smoke incompleta")
    atomic_json(marker, {"status": "passed", "inputs_sha256": inputs,
                         "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                         "external_predictions": len(predictions),
                         "model_sha256": sha256_file(model / "model.pth"),
                         "predictions_sha256": sha256_file(model / "predictions_validation.parquet")})
    return marker


def collect_metrics(run_root: Path) -> Path:
    root = run_root / "results/expansion_study"
    aggregate = root / "aggregates"
    marker = aggregate / "complete.json"
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if (previous.get("models") == len(REPRESENTATIONS) * len(SEEDS)
                and previous.get("external_per_model") == COUNTS["validation"]
                and all((aggregate / name).is_file()
                        and previous.get(key) == sha256_file(aggregate / name)
                        for name, key in (("overall.csv", "overall_sha256"),
                                          ("by_source.csv", "by_source_sha256")))):
            return aggregate
        raise ValueError(f"Agregado concluído divergente: {aggregate}")
    split_manifest = json.loads((run_root / "results/protocol/transformer_split_manifest.json")
                                .read_text(encoding="utf-8"))
    test_ids = set(map(str, split_manifest["test_ids"]))
    overall, by_source = [], []
    for representation in REPRESENTATIONS:
        for seed in SEEDS:
            model = root / "models" / representation / f"seed-{seed}"
            complete = json.loads((model / "complete.json").read_text(encoding="utf-8"))
            if (len(complete.get("checksums", {})) != 4
                    or any(sha256_file(model / name) != digest
                           for name, digest in complete["checksums"].items())):
                raise ValueError(f"Modelo incompleto ou divergente: {model}")
            metrics = json.loads((model / "metrics.json").read_text(encoding="utf-8"))
            for split in ("test_internal", "validation"):
                pred = pd.read_parquet(model / f"predictions_{split}.parquet")
                source_split = "train" if split == "test_internal" else "validation"
                metadata = pd.read_parquet(_source_path(run_root, source_split),
                                           columns=["id", "label", "dataset_origin"])
                joined = pred.merge(metadata, left_on="sample_id", right_on="id",
                                    validate="one_to_one", suffixes=("", "_source"))
                if len(joined) != len(pred) or not joined.label.eq(joined.label_source).all():
                    raise ValueError(f"Predições desalinhadas: {representation}/{seed}/{split}")
                if split == "test_internal" and set(joined.sample_id.astype(str)) != test_ids:
                    raise ValueError(f"Teste interno incompleto: {representation}/{seed}")
                if split == "validation" and (len(joined) != COUNTS["validation"]
                                               or joined.sample_id.nunique() != COUNTS["validation"]):
                    raise ValueError("Validação externa incompleta")
                common = {"representation": representation, "seed": seed, "split": split}
                metric = metrics["metrics"][split]
                overall.append({**common, "support": len(joined), **metric})
                for source, group in joined.groupby("dataset_origin", dropna=False):
                    scores = compute_metrics(group.label.to_numpy(), group.predicted_label.to_numpy(),
                                             y_prob=group.probability_scam.to_numpy())
                    ham = int(group.label.eq(0).sum())
                    scam = int(group.label.eq(1).sum())
                    if not ham or not scam:
                        for key in ("f1_macro", "precision_macro", "recall_macro", "roc_auc", "pr_auc"):
                            scores[key] = None
                    if not scam:
                        scores["f1_scam"] = None
                        scores["recall_scam"] = None
                    if not (scores["TP"] + scores["FP"]):
                        scores["precision_scam"] = None
                    by_source.append({**common, "dataset_origin": str(source), "support": len(group),
                                      "ham": ham, "scam": scam,
                                      "single_class": not (ham and scam), **scores})
    aggregate.mkdir(parents=True, exist_ok=True)
    for name, frame in (("overall.csv", pd.DataFrame(overall)),
                        ("by_source.csv", pd.DataFrame(by_source))):
        temporary = aggregate / f"{name}.partial"
        frame.to_csv(temporary, index=False)
        temporary.replace(aggregate / name)
    atomic_json(marker, {
        "models": len(REPRESENTATIONS) * len(SEEDS),
        "external_per_model": COUNTS["validation"],
        "overall_sha256": sha256_file(aggregate / "overall.csv"),
        "by_source_sha256": sha256_file(aggregate / "by_source.csv")})
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--winner", type=Path)
    parser.add_argument("--representation", choices=REPRESENTATIONS)
    parser.add_argument("--split", choices=tuple(COUNTS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("action", choices=("cache-shard", "collect-cache", "train", "collect-metrics", "smoke"))
    args = parser.parse_args()
    if args.action == "cache-shard":
        result = cache_shard(args.run_root, args.representation, args.split, args.shard, args.shards)
    elif args.action == "collect-cache":
        result = collect_cache(args.run_root, args.representation, args.split, args.shards)
    elif args.action == "train":
        result = train(args.run_root, args.representation, args.seed, args.winner)
    elif args.action == "smoke":
        result = smoke(args.run_root, args.winner, args.shards,
                       int(os.environ.get("HORUS_VALIDATION_SHARDS", "4")))
    else:
        result = collect_metrics(args.run_root)
    print(result)


if __name__ == "__main__":
    main()
