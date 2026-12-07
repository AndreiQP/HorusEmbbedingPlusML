"""Piloto de explicabilidade BGE congelada com amostra interna e validação completa."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import _atomic_json, _sha256, configure

VERSION = 1
SEEDS = (42, 52, 62)
QUOTAS = {
    "TeleAntiFraud": 400, "generated": 400, "Fraud-R1": 200,
    "Rockenzo": 400, "ai-agentic": 277,
    "Scam-and-non-scam": 224, "MultiWOZ": 204,
}
SOURCE_POPULATION = {
    "TeleAntiFraud": 2722, "generated": 2049, "Fraud-R1": 1731,
    "Rockenzo": 1014, "ai-agentic": 439,
    "Scam-and-non-scam": 224, "MultiWOZ": 204,
}
REPRESENTATIONS = (
    "speaker_block_4", "speaker_block_8",
    "chronological_window_4", "chronological_window_8",
)
SPLITS = ("test_internal", "validation")
SHARDS = 8
MICRO_SHARDS = 2
RELATIVE = Path("results/bge_v2/window_pilot/v1")
META_COLUMNS = (
    "id", "label", "dataset_origin", "category", "subcategory", "scenario",
    "semantic_origin", "origin", "quality_status", "source_id", "parent_id",
    "n_messages", "auxiliary", "content_type", "interaction_type",
    "training_eligible", "message_ids_json", "metadata_json",
    "record_metadata_json", "messages_metadata_json",
)
MACRO_TABLES = ("conversation_metrics", "unit_effects", "fidelity", "stability")
MICRO_TABLES = ("span_effects", "random_controls")


def _root(run_root: Path) -> Path:
    root = configure(run_root)
    from machine_learning import cache, data
    from machine_learning.studies import common, hierarchical_perturbation
    cache._EXPERIMENT_RESULTS_DIR = str(root / "results")
    data._DATASETS_ROOT = str(root / "datasets")
    common.RESULTS_ROOT = root / "results"
    common.TRANSFORMER_STUDIES = root / "results/transformer/studies"
    hierarchical_perturbation.RESULTS_ROOT = root / "results"
    return root


def _study(root: Path) -> Path:
    return root / RELATIVE


def _source(root: Path, split: str) -> Path:
    name = "dataset_train" if split == "test_internal" else "dataset_validation"
    return root / "datasets" / name / "processed/messages_transformer/bge_chunks.parquet"


def _old_cache(root: Path) -> Path:
    return root / "results/transformer/studies/hierarchical_explainability/context_blocks/cache"


def _cache_paths(root: Path, rep: str, split: str) -> tuple[Path, Path, Path]:
    source_split = "train" if split == "test_internal" else "validation"
    base = (_study(root) / "cache" if rep == "speaker_block_8" else _old_cache(root)) / rep
    sequence = base / f"{source_split}.parquet"
    blocks = base / f"{source_split}_blocks.parquet"
    return sequence, blocks, sequence.with_suffix(".manifest.json")


def _digest(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _read_manifest(root: Path) -> dict:
    manifest = json.loads((_study(root) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version") != VERSION:
        raise ValueError("Manifesto do piloto incompatível")
    return manifest


def _read_metadata(root: Path, split: str) -> pd.DataFrame:
    frame = pd.read_parquet(_source(root, split), columns=list(META_COLUMNS))
    frame["id"] = frame.id.astype(str)
    if frame.id.duplicated().any() or not frame.label.isin((0, 1)).all():
        raise ValueError(f"IDs ou rótulos inválidos: {split}")
    return frame


def _cache_checksums(root: Path, rep: str, split: str, *, verify: bool) -> dict:
    sequence, blocks, path = _cache_paths(root, rep, split)
    record = json.loads(path.read_text(encoding="utf-8"))
    checksums = (record["checksums"] if rep == "speaker_block_8" else {
        "sequence": record["sequence_sha256"], "blocks": record["blocks_sha256"],
    })
    if verify and (_sha256(sequence) != checksums["sequence"] or _sha256(blocks) != checksums["blocks"]):
        raise ValueError(f"Checksum inválido: {rep}/{split}")
    return checksums


def select_internal_sample(train: pd.DataFrame, quotas: dict[str, int] = QUOTAS,
                           seed: int = 42) -> pd.DataFrame:
    """Sorteio reproduzível por fonte, sem condição sobre rótulo ou cenário."""
    if train.id.astype(str).duplicated().any():
        raise ValueError("IDs duplicados no teste interno")
    if set(train.dataset_origin) != set(quotas):
        raise ValueError("Fontes inesperadas no teste interno")
    selected = []
    for source, quota in quotas.items():
        group = train[train.dataset_origin.eq(source)].copy()
        if len(group) < quota:
            raise ValueError(f"Fonte insuficiente: {source} ({len(group)} < {quota})")
        group["_draw"] = group.id.astype(str).map(lambda value: _digest([seed, source, value]))
        selected.append(group.sort_values(["_draw", "id"]).head(quota).drop(columns="_draw"))
    return pd.concat(selected, ignore_index=True)


def prepare(run_root: Path) -> dict:
    root = _root(run_root)
    study = _study(root)
    if (study / "manifest.json").exists():
        manifest = validate_prepared(root)
        for rep in REPRESENTATIONS:
            if rep == "speaker_block_8":
                continue
            for split in SPLITS:
                if _cache_checksums(root, rep, split, verify=True) != manifest["existing_cache_checksums"][f"{rep}:{split}"]:
                    raise ValueError(f"Cache alterado: {rep}/{split}")
        return manifest
    split_path = root / "results/protocol/transformer_split_manifest.json"
    test_ids = set(map(str, json.loads(split_path.read_text(encoding="utf-8"))["test_ids"]))
    train = _read_metadata(root, "test_internal")
    train = train[train.id.isin(test_ids)].copy()
    external = _read_metadata(root, "validation")
    if len(train) != len(test_ids) or len(train) != 8383 or len(external) != 5257:
        raise ValueError("Contagem do teste interno ou validação externa inesperada")
    if train.dataset_origin.value_counts().to_dict() != SOURCE_POPULATION:
        raise ValueError("População das fontes do teste interno mudou")
    selected = select_internal_sample(train)
    if len(selected) != 2105:
        raise ValueError("Amostra interna incompleta")
    selected["split"] = "test_internal"
    external["split"] = "validation"
    metadata = pd.concat([selected, external], ignore_index=True).sort_values(["split", "id"])
    existing = {}
    from machine_learning.studies.context_block_explainability import _source_fingerprint
    source_fingerprints = {}
    for split in SPLITS:
        source = pd.read_parquet(_source(root, split), columns=["id", "label", "text"])
        source = source.rename(columns={"id": "sample_id"})
        source["sample_id"] = source.sample_id.astype(str)
        source_fingerprints[split] = _source_fingerprint(source)
    for rep in REPRESENTATIONS:
        if rep == "speaker_block_8":
            continue
        for split in SPLITS:
            _, _, cache_manifest = _cache_paths(root, rep, split)
            cache_record = json.loads(cache_manifest.read_text(encoding="utf-8"))
            expected_count = 41913 if split == "test_internal" else 5257
            if (cache_record.get("source_fingerprint") != source_fingerprints[split]
                    or cache_record.get("representation") != rep
                    or cache_record.get("max_original_messages") != 100
                    or cache_record.get("conversations") != expected_count):
                raise ValueError(f"Cache de outra origem ou política: {rep}/{split}")
            existing[f"{rep}:{split}"] = _cache_checksums(root, rep, split, verify=True)
    final_path = root / "results/transformer/finalists/bge/summary.json"
    finalists = json.loads(final_path.read_text(encoding="utf-8"))
    if {int(row["seed"]) for row in finalists["seeds"]} != set(SEEDS):
        raise ValueError("Checkpoints canônicos incompletos")
    from machine_learning.studies.hierarchical_perturbation import resolve_bge_finalist_checkpoint
    checkpoints = {
        str(seed): _sha256(resolve_bge_finalist_checkpoint(
            seed=seed, checkpoint_root=root / "results/transformer"))
        for seed in SEEDS
    }
    from machine_learning.studies.context_block_explainability import _atomic_parquet
    _atomic_parquet(study / "metadata.parquet", metadata)
    observed = (metadata.groupby(["split", "dataset_origin", "label"], dropna=False)
                .size().reset_index(name="count"))
    manifest = {
        "version": VERSION, "seed": 42, "quotas": QUOTAS,
        "source_population": SOURCE_POPULATION,
        "representations": list(REPRESENTATIONS), "seeds": list(SEEDS),
        "selected_ids": selected.id.astype(str).tolist(),
        "external_ids": external.id.astype(str).tolist(),
        "observed_source_class": observed.to_dict("records"),
        "dataset_manifest_sha256": _sha256(root / "dataset_manifest.json"),
        "split_manifest_sha256": _sha256(split_path),
        "finalist_summary_sha256": _sha256(final_path),
        "checkpoint_sha256": checkpoints,
        "metadata_sha256": _sha256(study / "metadata.parquet"),
        "existing_cache_checksums": existing,
        "source_fingerprints": source_fingerprints,
    }
    manifest["study_hash"] = _digest(manifest)
    _atomic_json(study / "manifest.json", manifest)
    return manifest


def validate_prepared(root: Path) -> dict:
    manifest = _read_manifest(root)
    for path, field in (
        (root / "dataset_manifest.json", "dataset_manifest_sha256"),
        (root / "results/protocol/transformer_split_manifest.json", "split_manifest_sha256"),
        (root / "results/transformer/finalists/bge/summary.json", "finalist_summary_sha256"),
        (_study(root) / "metadata.parquet", "metadata_sha256"),
    ):
        if _sha256(path) != manifest[field]:
            raise ValueError(f"Origem do piloto alterada: {path}")
    from machine_learning.studies.hierarchical_perturbation import resolve_bge_finalist_checkpoint
    for seed, digest in manifest["checkpoint_sha256"].items():
        checkpoint = resolve_bge_finalist_checkpoint(
            seed=int(seed), checkpoint_root=root / "results/transformer")
        if _sha256(checkpoint) != digest:
            raise ValueError(f"Checkpoint canônico alterado: seed {seed}")
    return manifest


def speaker_blocks(text: str, size: int):
    """Agrupa até size falas de cada pessoa, mesmo com outras falas intercaladas."""
    from machine_learning.studies.context_block_explainability import _compose_block
    from machine_learning.studies.hierarchical_perturbation import parse_conversation
    if size not in (4, 8):
        raise ValueError(size)
    turns = parse_conversation(text, max_turns=100)
    groups = []
    for speaker in ("Suspect", "Innocent", "Unknown"):
        own = [turn for turn in turns if turn.speaker == speaker]
        groups.extend(own[start:start + size] for start in range(0, len(own), size))
    groups.sort(key=lambda group: group[0].model_index)
    return [_compose_block(f"speaker_block_{size}", group, block_index=index, expected_size=size)
            for index, group in enumerate(groups)]


def cache_task(run_root: Path, index: int) -> dict:
    root = _root(run_root)
    manifest = validate_prepared(root)
    if index not in (0, 1):
        raise ValueError(index)
    split = SPLITS[index]
    sequence_path, blocks_path, manifest_path = _cache_paths(root, "speaker_block_8", split)
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Cache de outra amostra")
        _cache_checksums(root, "speaker_block_8", split, verify=True)
        return previous
    ids = set(manifest["selected_ids" if split == "test_internal" else "external_ids"])
    text = pd.read_parquet(_source(root, split), columns=["id", "label", "text"])
    text["id"] = text.id.astype(str)
    text = text[text.id.isin(ids)].sort_values("id")
    if len(text) != len(ids):
        raise ValueError("IDs ausentes do cache speaker_block_8")
    from machine_learning.studies.context_block_explainability import (
        _atomic_parquet, _encode_unique, _token_metadata,
    )
    from machine_learning.studies.hierarchical_perturbation import load_bge_encoder
    prepared = [(row, speaker_blocks(row.text, 8)) for row in text.itertuples(index=False)]
    if any(not blocks for _, blocks in prepared):
        raise ValueError("Conversa sem blocos")
    encoder = load_bge_encoder()
    lookup = _encode_unique(
        encoder, [value for _, blocks in prepared for block in blocks
                  for value in (block.text, block.neutral_text)], batch_size=32,
    )
    sequence_rows = []
    block_rows = []
    for row, blocks in prepared:
        vectors = np.stack([lookup[block.text] for block in blocks])
        neutral = np.stack([lookup[block.neutral_text] for block in blocks])
        if (vectors.shape != neutral.shape or vectors.shape != (len(blocks), 1024)
                or not np.isfinite(vectors).all() or not np.isfinite(neutral).all()):
            raise ValueError(f"Embedding inválido em speaker_block_8: {row.id}")
        sequence_rows.append({
            "sample_id": str(row.id), "label": int(row.label),
            "representation": "speaker_block_8",
            "source_split": "train" if split == "test_internal" else "validation",
            "n_original_messages": sum(len(block.message_model_indices) for block in blocks),
            "n_units": len(blocks),
            "embeddings": json.dumps(vectors.tolist(), separators=(",", ":")),
            "neutral_embeddings": json.dumps(neutral.tolist(), separators=(",", ":")),
            "text_hash": hashlib.sha256(str(row.text).encode()).hexdigest(),
        })
        token_counts, truncated, max_length = _token_metadata(encoder, [block.text for block in blocks])
        for block, length, was_truncated in zip(blocks, token_counts, truncated):
            block_rows.append({
                "sample_id": str(row.id), "label": int(row.label),
                "source_split": "train" if split == "test_internal" else "validation",
                **block.to_record(), "token_count": int(length),
                "max_token_length": int(max_length), "was_truncated": bool(was_truncated),
                "overlap_with_previous": 0, "overlap_fraction_with_previous": 0.0,
            })
    _atomic_parquet(sequence_path, pd.DataFrame(sequence_rows))
    _atomic_parquet(blocks_path, pd.DataFrame(block_rows))
    result = {
        "version": VERSION, "study_hash": manifest["study_hash"], "split": split,
        "sample_count": len(ids),
        "checksums": {"sequence": _sha256(sequence_path), "blocks": _sha256(blocks_path)},
    }
    _atomic_json(manifest_path, result)
    return result


def _task_spec(index: int, shards: int) -> tuple[str, str, int]:
    count = len(REPRESENTATIONS) * len(SPLITS) * shards
    if not 0 <= index < count:
        raise ValueError(f"Índice fora do array: {index}/{count}")
    combination, shard = divmod(index, shards)
    representation, split_index = divmod(combination, len(SPLITS))
    return REPRESENTATIONS[representation], SPLITS[split_index], shard


def _selected_ids(manifest: dict, split: str, shard: int, shards: int, *, micro: bool = False) -> list[str]:
    if micro:
        ids = manifest["ids"][split]
    else:
        ids = manifest["selected_ids" if split == "test_internal" else "external_ids"]
    ordered = sorted(map(str, ids), key=lambda value: hashlib.sha256(value.encode()).hexdigest())
    return [value for index, value in enumerate(ordered) if index % shards == shard]


def _task_dir(root: Path, rep: str, split: str, shard: int, *, micro: bool = False) -> Path:
    kind = "micro" if micro else "explanations"
    return _study(root) / kind / rep / split / f"shard-{shard:03d}"


def _signature(root: Path, manifest: dict, rep: str, split: str, shard: int, shards: int,
               *, micro_hash: str | None = None) -> str:
    checksums = _cache_checksums(root, rep, split, verify=False)
    if rep == "speaker_block_8":
        record = json.loads(_cache_paths(root, rep, split)[2].read_text(encoding="utf-8"))
        if record.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Cache speaker_block_8 de outro estudo")
    elif checksums != manifest["existing_cache_checksums"][f"{rep}:{split}"]:
        raise ValueError("Cache existente alterado")
    return _digest([VERSION, manifest["study_hash"], rep, split, shard, shards,
                    checksums, manifest["finalist_summary_sha256"], micro_hash])


def _complete(directory: Path, signature: str, tables: tuple[str, ...]) -> bool:
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record.get("status") != "complete" or record.get("signature") != signature:
        raise ValueError(f"Marcador incompatível: {marker}")
    for table in tables:
        path = directory / f"{table}.parquet"
        if not path.is_file() or record["checksums"].get(path.name) != _sha256(path):
            raise ValueError(f"Checksum inválido: {path}")
    return True


def _cache_subset(root: Path, rep: str, split: str, ids: list[str]):
    from machine_learning.studies.context_block_explainability import _context_blocks_from_frame
    sequence_path, block_path, _ = _cache_paths(root, rep, split)
    selected = [("sample_id", "in", ids)]
    sequences = pd.read_parquet(sequence_path, filters=selected)
    blocks = pd.read_parquet(block_path, filters=selected)
    sequences["sample_id"] = sequences.sample_id.astype(str)
    blocks["sample_id"] = blocks.sample_id.astype(str)
    if len(sequences) != len(ids) or set(sequences.sample_id) != set(ids):
        raise ValueError(f"Sequências e IDs desalinhados: {rep}/{split}")
    groups = {str(sample_id): _context_blocks_from_frame(group, rep)
              for sample_id, group in blocks.groupby("sample_id", sort=False)}
    if set(groups) != set(ids):
        raise ValueError(f"Blocos e IDs desalinhados: {rep}/{split}")
    return sequences.set_index("sample_id"), groups


def _checked_vectors(row, blocks, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    original = np.asarray(json.loads(row.embeddings), dtype=np.float32)
    neutral = np.asarray(json.loads(row.neutral_embeddings), dtype=np.float32)
    expected = (len(blocks), 1024)
    if (original.shape != expected or neutral.shape != expected
            or not np.isfinite(original).all() or not np.isfinite(neutral).all()):
        raise ValueError(f"Vetores desalinhados ou não finitos: {sample_id}")
    return original, neutral


def _stability(base: pd.DataFrame, other: pd.DataFrame, split: str, rep: str, seed: int,
               sample_id: str) -> dict:
    base_top = set(base.nlargest(6, "abs_delta_logit").model_index.astype(int))
    other_top = set(other.nlargest(6, "abs_delta_logit").model_index.astype(int))
    comparison = base[["model_index", "delta_logit", "abs_delta_logit"]].merge(
        other[["model_index", "delta_logit", "abs_delta_logit"]],
        on="model_index", suffixes=("_base", "_other"), validate="one_to_one",
    )
    agrees = int(base.predicted_label.iloc[0]) == int(other.predicted_label.iloc[0])
    result = {
        "sample_id": sample_id, "split": split, "representation": rep,
        "model_mode": "frozen_probe", "base_seed": 42, "compared_seed": seed,
        "prediction_agreement": agrees,
        "top_k_overlap": len(base_top & other_top),
        "top_k_jaccard": len(base_top & other_top) / max(len(base_top | other_top), 1),
        "rank_spearman": comparison.abs_delta_logit_base.corr(
            comparison.abs_delta_logit_other, method="spearman"),
        "rank_kendall": comparison.abs_delta_logit_base.corr(
            comparison.abs_delta_logit_other, method="kendall"),
    }
    if not agrees:
        for key in ("top_k_overlap", "top_k_jaccard", "rank_spearman", "rank_kendall"):
            result[key] = np.nan
    return result


def explain_task(run_root: Path, index: int, shards: int = SHARDS) -> dict:
    root = _root(run_root)
    manifest = validate_prepared(root)
    rep, split, shard = _task_spec(index, shards)
    signature = _signature(root, manifest, rep, split, shard, shards)
    directory = _task_dir(root, rep, split, shard)
    if _complete(directory, signature, MACRO_TABLES):
        return {"status": "reused", "index": index}
    ids = _selected_ids(manifest, split, shard, shards)
    sequence, blocks = _cache_subset(root, rep, split, ids)
    metadata = pd.read_parquet(_study(root) / "metadata.parquet", columns=["id", "split", "label"])
    labels = metadata[metadata.split.eq(split)].set_index("id").label
    import torch
    from machine_learning.studies.context_block_explainability import (
        _atomic_parquet, explain_context_sequence,
    )
    from machine_learning.studies.hierarchical_perturbation import load_bge_finalist_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {seed: load_bge_finalist_model(seed=seed, device=device,
              checkpoint_root=root / "results/transformer")[0].eval() for seed in SEEDS}
    output: dict[str, list[pd.DataFrame]] = {name: [] for name in MACRO_TABLES}
    for sample_id in ids:
        row = sequence.loc[sample_id]
        label = int(labels.loc[sample_id])
        if int(row.label) != label:
            raise ValueError(f"Rótulo desalinhado: {sample_id}")
        original, neutral = _checked_vectors(row, blocks[sample_id], sample_id)
        units_by_seed = {}
        for seed, model in models.items():
            frames = explain_context_sequence(
                model=model, encoder=None, device=device, representation=rep,
                model_mode="frozen_probe", seed=seed, split=split,
                sample_id=sample_id, label=label, blocks=blocks[sample_id],
                original=original, neutral=neutral, include_micro=False,
            )
            units_by_seed[seed] = frames["unit_effects"]
            for name in ("conversation_metrics", "unit_effects", "fidelity"):
                output[name].append(frames[name])
        for seed in (52, 62):
            output["stability"].append(pd.DataFrame([_stability(
                units_by_seed[42], units_by_seed[seed], split, rep, seed, sample_id)]))
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, frames in output.items():
        path = directory / f"{name}.parquet"
        _atomic_parquet(path, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
        checksums[path.name] = _sha256(path)
    result = {"status": "complete", "version": VERSION, "index": index,
              "representation": rep, "split": split, "sample_count": len(ids),
              "signature": signature, "checksums": checksums}
    _atomic_json(directory / "complete.json", result)
    return result


def pending(run_root: Path, stage: str, shards: int = SHARDS) -> list[int]:
    root = _root(run_root)
    manifest = validate_prepared(root)
    if stage == "cache":
        result = []
        for index, split in enumerate(SPLITS):
            path = _cache_paths(root, "speaker_block_8", split)[2]
            if not path.exists():
                result.append(index)
            else:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("study_hash") != manifest["study_hash"]:
                    raise ValueError(f"Cache incompatível: {path}")
                _cache_checksums(root, "speaker_block_8", split, verify=True)
        return result
    if stage == "explain":
        tables, count, micro = MACRO_TABLES, len(REPRESENTATIONS) * len(SPLITS) * shards, None
    elif stage == "micro":
        micro = _micro_manifest(root)
        tables = MICRO_TABLES
        count = len(REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS
        shards = MICRO_SHARDS
    else:
        raise ValueError(stage)
    missing = []
    for index in range(count):
        rep, split, shard = _task_spec(index, shards)
        try:
            signature = _signature(root, manifest, rep, split, shard, shards,
                                   micro_hash=micro["micro_hash"] if micro else None)
        except FileNotFoundError:
            missing.append(index)
            continue
        if not _complete(_task_dir(root, rep, split, shard, micro=bool(micro)), signature, tables):
            missing.append(index)
    return missing


def prepare_micro(run_root: Path, shards: int = SHARDS) -> dict:
    root = _root(run_root)
    manifest = validate_prepared(root)
    if pending(root, "explain", shards):
        raise RuntimeError("Explicações macro ainda incompletas")
    path = _study(root) / "micro_manifest.json"
    if path.exists():
        return _micro_manifest(root)
    from machine_learning.cache import ModelCache
    finalists = json.loads((root / "results/transformer/finalists/bge/summary.json").read_text(encoding="utf-8"))
    run_id = next(str(row["run_id"]) for row in finalists["seeds"] if int(row["seed"]) == 42)
    metadata = pd.read_parquet(_study(root) / "metadata.parquet",
                               columns=["id", "split", "dataset_origin", "label"])
    samples = {}
    for split in SPLITS:
        bundle = ModelCache.load_prediction_bundle("transformer", run_id, split)
        if "sample_ids" not in bundle:
            raise ValueError(f"Predições canônicas sem IDs: {split}")
        predictions = pd.DataFrame({
            "id": bundle["sample_ids"].astype(str), "y_true": bundle["y_true"].astype(int),
            "y_pred": bundle["y_pred"].astype(int),
        })
        frame = metadata[metadata.split.eq(split)].merge(predictions, on="id", validate="one_to_one")
        if len(frame) != len(manifest["selected_ids" if split == "test_internal" else "external_ids"]):
            raise ValueError(f"Predições canônicas incompletas: {split}")
        if not frame.label.eq(frame.y_true).all():
            raise ValueError(f"Rótulos canônicos desalinhados: {split}")
        frame["correct"] = frame.label.eq(frame.y_pred)
        chosen = []
        for _, group in frame.groupby(["dataset_origin", "label", "correct"]):
            group = group.copy()
            group["_draw"] = group.id.map(lambda value: _digest([42, "micro", value]))
            chosen.extend(group.sort_values(["_draw", "id"]).head(5).id.astype(str))
        samples[split] = sorted(set(chosen))
    result = {
        "version": VERSION, "study_hash": manifest["study_hash"],
        "selection": "até 5 acertos e 5 erros por fonte e classe; seed canônica 42",
        "ids": samples, "counts": {split: len(ids) for split, ids in samples.items()},
        "canonical_run_id": run_id,
    }
    result["micro_hash"] = _digest(result)
    _atomic_json(path, result)
    return result


def _micro_manifest(root: Path) -> dict:
    result = json.loads((_study(root) / "micro_manifest.json").read_text(encoding="utf-8"))
    if result.get("study_hash") != validate_prepared(root)["study_hash"]:
        raise ValueError("Amostra micro pertence a outro piloto")
    if result.get("micro_hash") != _digest({key: value for key, value in result.items() if key != "micro_hash"}):
        raise ValueError("Hash da amostra micro inválido")
    return result


def micro_task(run_root: Path, index: int) -> dict:
    root = _root(run_root)
    manifest = validate_prepared(root)
    micro = _micro_manifest(root)
    rep, split, shard = _task_spec(index, MICRO_SHARDS)
    signature = _signature(root, manifest, rep, split, shard, MICRO_SHARDS,
                           micro_hash=micro["micro_hash"])
    directory = _task_dir(root, rep, split, shard, micro=True)
    if _complete(directory, signature, MICRO_TABLES):
        return {"status": "reused", "index": index}
    ids = _selected_ids(micro, split, shard, MICRO_SHARDS, micro=True)
    sequences, blocks = _cache_subset(root, rep, split, ids)
    metadata = pd.read_parquet(_study(root) / "metadata.parquet", columns=["id", "split", "label"])
    labels = metadata[metadata.split.eq(split)].set_index("id").label
    import torch
    from machine_learning.studies.context_block_explainability import (
        _atomic_parquet, explain_context_sequence,
    )
    from machine_learning.studies.hierarchical_perturbation import load_bge_encoder, load_bge_finalist_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_bge_finalist_model(seed=42, device=device,
                                    checkpoint_root=root / "results/transformer")[0].eval()
    encoder = load_bge_encoder(device=device)
    output: dict[str, list[pd.DataFrame]] = {name: [] for name in MICRO_TABLES}
    for sample_id in ids:
        row = sequences.loc[sample_id]
        label = int(labels.loc[sample_id])
        if int(row.label) != label:
            raise ValueError(f"Rótulo desalinhado: {sample_id}")
        original, neutral = _checked_vectors(row, blocks[sample_id], sample_id)
        frames = explain_context_sequence(
            model=model, encoder=encoder, device=device, representation=rep,
            model_mode="frozen_probe", seed=42, split=split,
            sample_id=sample_id, label=label, blocks=blocks[sample_id],
            original=original, neutral=neutral, include_micro=True,
        )
        for name in MICRO_TABLES:
            if not frames[name].empty:
                output[name].append(frames[name])
    directory.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name, frames in output.items():
        path = directory / f"{name}.parquet"
        _atomic_parquet(path, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
        checksums[path.name] = _sha256(path)
    result = {"status": "complete", "version": VERSION, "index": index,
              "sample_count": len(ids), "signature": signature, "checksums": checksums}
    _atomic_json(directory / "complete.json", result)
    return result


def _weighted_metrics(frame: pd.DataFrame, weight: np.ndarray) -> dict:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix, f1_score,
        precision_score, recall_score,
    )
    true = frame.label.to_numpy(int)
    pred = frame.predicted_label.to_numpy(int)
    prob = frame.baseline_probability_scam.to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1], sample_weight=weight).ravel()
    both = len(np.unique(true)) == 2
    return {
        "support": len(frame), "support_ham": int((true == 0).sum()),
        "support_scam": int((true == 1).sum()),
        "accuracy": float(accuracy_score(true, pred, sample_weight=weight)),
        "f1_macro": float(f1_score(true, pred, labels=[0, 1], average="macro",
                                    sample_weight=weight, zero_division=0)) if both else np.nan,
        "f1_scam": float(f1_score(true, pred, pos_label=1, sample_weight=weight,
                                   zero_division=0)) if (true == 1).any() else np.nan,
        "precision_scam": float(precision_score(true, pred, pos_label=1,
                                                 sample_weight=weight, zero_division=0))
        if (true == 1).any() else np.nan,
        "recall_scam": float(recall_score(true, pred, pos_label=1,
                                          sample_weight=weight, zero_division=0))
        if (true == 1).any() else np.nan,
        "pr_auc": float(average_precision_score(true, prob, sample_weight=weight)) if both else np.nan,
        "TN": float(tn), "FP": float(fp), "FN": float(fn), "TP": float(tp),
        "undefined_single_class": not both,
    }


def _observed(metadata: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in ("label", "category", "subcategory", "scenario"):
        values = metadata[field].fillna("Unknown").astype(str)
        for (split, source, value), group in metadata.groupby(
            [metadata.split, metadata.dataset_origin, values], dropna=False,
        ):
            rows.append({"split": split, "dataset_origin": source, "field": field,
                         "value": value, "count": len(group)})
    return pd.DataFrame(rows)


def _cohort_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Publica suportes, confusão e métricas para anotações observadas."""
    rows = []
    for field in ("dataset_origin", "semantic_origin", "origin", "quality_status",
                  "category", "subcategory", "scenario"):
        values = predictions[field].fillna("Unknown").astype(str)
        for (split, rep, seed, value), group in predictions.groupby(
            [predictions.split, predictions.representation, predictions.seed, values],
            dropna=False,
        ):
            metrics = _weighted_metrics(group, np.ones(len(group)))
            rows.append({"split": split, "representation": rep, "model_mode": "frozen_probe",
                         "seed": int(seed), "field": field, "value": value,
                         "available_for_inference": len(group) >= 5,
                         **metrics})
    return pd.DataFrame(rows)


def _canonical_agreement(root: Path, predictions: pd.DataFrame) -> pd.DataFrame:
    from machine_learning.cache import ModelCache
    finalist = json.loads((root / "results/transformer/finalists/bge/summary.json").read_text(encoding="utf-8"))
    rows = []
    for seed_row in finalist["seeds"]:
        seed = int(seed_row["seed"])
        for split in SPLITS:
            bundle = ModelCache.load_prediction_bundle("transformer", seed_row["run_id"], split)
            canonical = pd.DataFrame({
                "sample_id": bundle["sample_ids"].astype(str),
                "canonical_prediction": bundle["y_pred"].astype(int),
                "canonical_probability": bundle["y_prob"].astype(float),
            })
            for rep in REPRESENTATIONS:
                group = predictions[
                    predictions.split.eq(split) & predictions.seed.eq(seed)
                    & predictions.representation.eq(rep)
                ]
                paired = group.merge(canonical, on="sample_id", validate="one_to_one")
                if len(paired) != len(group):
                    raise ValueError(f"Predições canônicas desalinhadas: {rep}/{split}/{seed}")
                if paired.empty:
                    continue
                baseline = np.log(np.clip(paired.canonical_probability, 1e-12, 1 - 1e-12) /
                                  np.clip(1 - paired.canonical_probability, 1e-12, 1))
                rows.append({
                    "split": split, "representation": rep, "model_mode": "frozen_probe",
                    "seed": seed, "n": len(paired),
                    "prediction_agreement": float(
                        paired.predicted_label.eq(paired.canonical_prediction).mean()),
                    "mean_abs_logit_shift": float(np.abs(paired.baseline_logit.to_numpy() - baseline).mean()),
                })
    return pd.DataFrame(rows)


def _paired_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, seed), group in predictions.groupby(["split", "seed"]):
        for size in (4, 8):
            sliding = group[group.representation.eq(f"chronological_window_{size}")]
            speaker = group[group.representation.eq(f"speaker_block_{size}")]
            merged = sliding[["sample_id", "label", "predicted_label", "baseline_probability_scam"]].merge(
                speaker[["sample_id", "label", "predicted_label", "baseline_probability_scam"]],
                on=["sample_id", "label"], suffixes=("_sliding", "_speaker"),
                validate="one_to_one",
            )
            if not merged.empty:
                rows.append({
                    "split": split, "seed": int(seed), "window_size": size,
                    "matched": len(merged),
                    "prediction_disagreement": float((
                        merged.predicted_label_sliding != merged.predicted_label_speaker).mean()),
                    "accuracy_delta_speaker_minus_sliding": float(
                        merged.predicted_label_speaker.eq(merged.label).mean()
                        - merged.predicted_label_sliding.eq(merged.label).mean()),
                    "probability_delta_speaker_minus_sliding": float((
                        merged.baseline_probability_scam_speaker
                        - merged.baseline_probability_scam_sliding).mean()),
                })
    return pd.DataFrame(rows)


def _fidelity_reports(paths: list[Path], aggregate: Path) -> None:
    """Consolida fidelidade em fluxo, inclusive k95 e k_joint por conversa."""
    from machine_learning.studies.context_block_explainability import (
        _atomic_parquet, _k_points, _stream_parquet_files,
    )
    if not paths:
        return
    _stream_parquet_files(paths, aggregate / "fidelity.parquet")
    point_frames = []
    summaries: dict[tuple, list[float]] = {}
    category_summaries: dict[tuple, list[float]] = {}
    metrics = ("comprehensiveness", "comprehensiveness_logit_aligned",
               "sufficiency_distance", "sufficiency_distance_logit",
               "cumulative_evidence_mass_logit", "redundancy_gap_logit",
               "unique_messages_covered", "coverage_fraction", "redundancy_ratio")
    group_cols = ("split", "representation", "model_mode", "seed", "ranking_policy", "top_k")
    for path in paths:
        frame = pd.read_parquet(path)
        if frame.empty:
            continue
        point_frames.append(_k_points(frame))
        for keys, group in frame.groupby(list(group_cols)):
            for metric in metrics:
                values = group[metric].to_numpy(float)
                values = values[np.isfinite(values)]
                if len(values):
                    cell = summaries.setdefault((*keys, metric), [0.0, 0.0, 0.0])
                    cell[0] += len(values)
                    cell[1] += float(values.sum())
                    cell[2] += float(np.square(values).sum())
        for keys, group in frame.groupby([*group_cols, "prediction_category"]):
            for metric in metrics:
                values = group[metric].to_numpy(float)
                values = values[np.isfinite(values)]
                if len(values):
                    cell = category_summaries.setdefault((*keys, metric), [0.0, 0.0, 0.0])
                    cell[0] += len(values)
                    cell[1] += float(values.sum())
                    cell[2] += float(np.square(values).sum())
    _atomic_parquet(aggregate / "quantity_points.parquet",
                    pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame())
    rows = []
    for keys, (count, total, squares) in summaries.items():
        mean = total / count
        variance = max(0.0, (squares - total * total / count) / (count - 1)) if count > 1 else 0.0
        sem = np.sqrt(variance / count)
        rows.append({
            **dict(zip((*group_cols, "metric"), keys)), "population": "all_available",
            "n": int(count), "mean": mean, "std": np.sqrt(variance), "sem": sem,
            "ci95_low": mean - 1.96 * sem, "ci95_high": mean + 1.96 * sem,
            "ci_method": "normal_approximation",
        })
    _atomic_parquet(aggregate / "metric_summary.parquet", pd.DataFrame(rows))
    category_rows = []
    for keys, (count, total, squares) in category_summaries.items():
        variance = max(0.0, (squares - total * total / count) / (count - 1)) if count > 1 else 0.0
        category_rows.append({
            **dict(zip((*group_cols, "prediction_category", "metric"), keys)),
            "population": "all_available", "n": int(count),
            "mean": total / count, "std": np.sqrt(variance),
        })
    _atomic_parquet(aggregate / "category_summary.parquet", pd.DataFrame(category_rows))


def verify_full_coverage(conversations: pd.DataFrame, manifest: dict) -> None:
    for rep in REPRESENTATIONS:
        for split in SPLITS:
            required = set(map(str, manifest["selected_ids" if split == "test_internal" else "external_ids"]))
            for seed in SEEDS:
                frame = conversations[
                    conversations.representation.eq(rep) & conversations.split.eq(split)
                    & conversations.seed.eq(seed)
                ]
                actual = frame.sample_id.astype(str)
                if len(frame) != len(required) or set(actual) != required:
                    raise ValueError(f"Cobertura incompleta: {rep}/{split}/seed-{seed}")


def collect(run_root: Path, shards: int = SHARDS) -> dict:
    root = _root(run_root)
    manifest = validate_prepared(root)
    aggregate = _study(root) / "aggregates"
    aggregate.mkdir(parents=True, exist_ok=True)
    marker = aggregate / "complete.json"
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("study_hash") != manifest["study_hash"]:
            raise ValueError("Agregado de outro piloto")
        for filename, digest in record["checksums"].items():
            if _sha256(aggregate / filename) != digest:
                raise ValueError(f"Agregado corrompido: {filename}")
        return json.loads((aggregate / "progress.json").read_text(encoding="utf-8"))
    from machine_learning.studies.common import atomic_csv
    from machine_learning.studies.context_block_explainability import (
        _atomic_parquet, _stream_parquet_files,
    )
    metadata = pd.read_parquet(_study(root) / "metadata.parquet")
    metadata["id"] = metadata.id.astype(str)
    atomic_csv(aggregate / "observed_metadata.csv", _observed(metadata))
    frames = []
    stability_paths, fidelity_paths, unit_paths, micro_paths = [], [], [], []
    completed = []
    for index in range(len(REPRESENTATIONS) * len(SPLITS) * shards):
        rep, split, shard = _task_spec(index, shards)
        try:
            signature = _signature(root, manifest, rep, split, shard, shards)
        except FileNotFoundError:
            continue
        directory = _task_dir(root, rep, split, shard)
        if _complete(directory, signature, MACRO_TABLES):
            frames.append(pd.read_parquet(directory / "conversation_metrics.parquet"))
            stability_paths.append(directory / "stability.parquet")
            fidelity_paths.append(directory / "fidelity.parquet")
            unit_paths.append(directory / "unit_effects.parquet")
            completed.append(index)
    if frames:
        conversations = pd.concat(frames, ignore_index=True)
        if conversations.duplicated(["split", "representation", "seed", "sample_id"]).any():
            raise ValueError("Predições duplicadas nos shards")
        predictions = conversations.merge(
            metadata, left_on=["split", "sample_id"], right_on=["split", "id"],
            suffixes=("", "_metadata"), validate="many_to_one",
        )
        if len(predictions) != len(conversations) or not predictions.label.eq(predictions.label_metadata).all():
            raise ValueError("Metadados e predições desalinhados")
        _atomic_parquet(aggregate / "predictions.parquet", predictions)
        _stream_parquet_files(unit_paths, aggregate / "unit_effects.parquet")
        _stream_parquet_files(stability_paths, aggregate / "stability.parquet")
        _fidelity_reports(fidelity_paths, aggregate)
        # O peso de cada fonte usa os 8.383 elegíveis, não a amostra.
        weights = {source: SOURCE_POPULATION[source] / quota for source, quota in QUOTAS.items()}
        rows = []
        for (split, rep, seed), group in predictions.groupby(["split", "representation", "seed"]):
            for source, view in [("ALL", group), *list(group.groupby("dataset_origin"))]:
                weight = (view.dataset_origin.map(weights).to_numpy(float)
                          if split == "test_internal" else np.ones(len(view)))
                rows.append({
                    "split": split, "representation": rep, "model_mode": "frozen_probe",
                    "seed": int(seed), "dataset_origin": source,
                    "weighted_internal": split == "test_internal",
                    **_weighted_metrics(view, weight),
                })
        atomic_csv(aggregate / "classification_metrics.csv", pd.DataFrame(rows))
        classes = []
        for (split, rep, seed, source, label), group in predictions.groupby(
            ["split", "representation", "seed", "dataset_origin", "label"]
        ):
            classes.append({
                "split": split, "representation": rep, "seed": int(seed),
                "dataset_origin": source, "label": int(label), "support": len(group),
                "correct": int(group.predicted_label.eq(group.label).sum()),
                "class_recall": float(group.predicted_label.eq(group.label).mean()),
            })
        atomic_csv(aggregate / "source_class_metrics.csv", pd.DataFrame(classes))
        atomic_csv(aggregate / "cohort_metrics.csv", _cohort_metrics(predictions))
        atomic_csv(aggregate / "canonical_agreement.csv", _canonical_agreement(root, predictions))
        atomic_csv(aggregate / "paired_comparison.csv", _paired_comparison(predictions))
    all_macro = len(completed) == len(REPRESENTATIONS) * len(SPLITS) * shards
    if all_macro:
        verify_full_coverage(conversations, manifest)
    micro_completed = []
    if (_study(root) / "micro_manifest.json").is_file():
        micro = _micro_manifest(root)
        for index in range(len(REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS):
            rep, split, shard = _task_spec(index, MICRO_SHARDS)
            signature = _signature(root, manifest, rep, split, shard, MICRO_SHARDS,
                                   micro_hash=micro["micro_hash"])
            directory = _task_dir(root, rep, split, shard, micro=True)
            if _complete(directory, signature, MICRO_TABLES):
                micro_completed.append(index)
        if len(micro_completed) == len(REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS:
            for name in MICRO_TABLES:
                micro_paths = [
                    _task_dir(root, *_task_spec(index, MICRO_SHARDS), micro=True) / f"{name}.parquet"
                    for index in micro_completed
                ]
                _stream_parquet_files(micro_paths, aggregate / f"{name}.parquet")
    status = "complete" if all_macro and len(micro_completed) == len(
        REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS else "partial"
    progress = {
        "status": status, "study_hash": manifest["study_hash"],
        "macro_completed": len(completed), "macro_total": len(REPRESENTATIONS) * len(SPLITS) * shards,
        "micro_completed": len(micro_completed),
        "micro_total": len(REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS,
        "macro_completed_indices": completed,
        "macro_missing_indices": sorted(set(range(len(REPRESENTATIONS) * len(SPLITS) * shards)) - set(completed)),
        "micro_completed_indices": micro_completed,
        "micro_missing_indices": sorted(set(range(len(REPRESENTATIONS) * len(SPLITS) * MICRO_SHARDS)) - set(micro_completed)),
        "test_internal_sample": len(manifest["selected_ids"]),
        "validation_external": len(manifest["external_ids"]),
    }
    _atomic_json(aggregate / "progress.json", progress)
    if status == "complete":
        filenames = (
            "observed_metadata.csv", "predictions.parquet", "unit_effects.parquet",
            "stability.parquet", "fidelity.parquet", "metric_summary.parquet",
            "category_summary.parquet",
            "quantity_points.parquet", "classification_metrics.csv",
            "source_class_metrics.csv", "canonical_agreement.csv",
            "cohort_metrics.csv",
            "paired_comparison.csv", "span_effects.parquet", "random_controls.parquet",
        )
        _atomic_json(marker, {"status": status, "study_hash": manifest["study_hash"],
                              "checksums": {name: _sha256(aggregate / name) for name in filenames}})
    return progress


def smoke(run_root: Path) -> dict:
    """Percorre cache existente, novo bloco, três seeds e uma perturbação textual."""
    root = _root(run_root)
    manifest = validate_prepared(root)
    marker = _study(root) / "smoke/complete.json"
    if marker.exists():
        result = json.loads(marker.read_text(encoding="utf-8"))
        if result.get("study_hash") != manifest["study_hash"] or result.get("status") != "passed":
            raise ValueError("Smoke incompatível")
        return result
    import torch
    from machine_learning.studies.context_block_explainability import _encode_unique, explain_context_sequence
    from machine_learning.studies.hierarchical_perturbation import load_bge_encoder, load_bge_finalist_model
    metadata = pd.read_parquet(_study(root) / "metadata.parquet", columns=["id", "split", "n_messages", "label"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_bge_encoder(device=device)
    models = {seed: load_bge_finalist_model(
        seed=seed, device=device, checkpoint_root=root / "results/transformer")[0].eval()
        for seed in SEEDS}
    results = []
    for split in SPLITS:
        candidates = metadata[metadata.split.eq(split)].sort_values(["n_messages", "id"])
        candidates = candidates[candidates.n_messages.ge(4)]
        sample = candidates.iloc[0]
        sample_id = str(sample.id)
        text = pd.read_parquet(_source(root, split), columns=["id", "text"])
        text["id"] = text.id.astype(str)
        conversation = str(text.set_index("id").loc[sample_id, "text"])
        for rep in REPRESENTATIONS:
            if rep == "speaker_block_8":
                blocks = speaker_blocks(conversation, 8)
                lookup = _encode_unique(
                    encoder, [value for block in blocks for value in (block.text, block.neutral_text)],
                    batch_size=8,
                )
                original = np.stack([lookup[block.text] for block in blocks])
                neutral = np.stack([lookup[block.neutral_text] for block in blocks])
            else:
                frame, groups = _cache_subset(root, rep, split, [sample_id])
                blocks = groups[sample_id]
                row = frame.loc[sample_id]
                original, neutral = _checked_vectors(row, blocks, sample_id)
            if original.shape != neutral.shape or original.shape != (len(blocks), 1024):
                raise ValueError(f"Smoke com vetores desalinhados: {rep}/{split}")
            for seed, model in models.items():
                frames = explain_context_sequence(
                    model=model, encoder=encoder, device=device, representation=rep,
                    model_mode="frozen_probe", seed=seed, split=split,
                    sample_id=sample_id, label=int(sample.label), blocks=blocks,
                    original=original, neutral=neutral, include_micro=(seed == 42 and rep == "speaker_block_8"),
                    top_units=1, max_ngram=2, controls_per_span=1,
                )
                if len(frames["conversation_metrics"]) != 1 or len(frames["unit_effects"]) != len(blocks):
                    raise ValueError(f"Smoke incompleto: {rep}/{split}/seed-{seed}")
                results.append({"split": split, "representation": rep, "seed": seed,
                                "sample_id": sample_id, "units": len(blocks),
                                "spans": len(frames["span_effects"])})
    result = {"status": "passed", "study_hash": manifest["study_hash"], "cases": results}
    _atomic_json(marker, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("action", choices=(
        "prepare", "smoke", "cache", "explain", "prepare-micro", "micro",
        "collect", "compare-full", "pending",
    ))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument("--stage", choices=("cache", "explain", "micro"))
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards deve ser positivo")
    if args.action == "prepare":
        result = prepare(args.run_root)
    elif args.action == "smoke":
        result = smoke(args.run_root)
    elif args.action == "cache":
        result = cache_task(args.run_root, args.index)
    elif args.action == "explain":
        result = explain_task(args.run_root, args.index, args.shards)
    elif args.action == "prepare-micro":
        result = prepare_micro(args.run_root, args.shards)
    elif args.action == "micro":
        result = micro_task(args.run_root, args.index)
    elif args.action == "collect":
        result = collect(args.run_root, args.shards)
    elif args.action == "compare-full":
        from .window_pilot_compare import compare_full
        result = compare_full(args.run_root)
    else:
        if not args.stage:
            parser.error("--stage é obrigatório em pending")
        result = pending(args.run_root, args.stage, args.shards)
    if args.action == "pending" and args.format == "csv":
        print(",".join(map(str, result)))
    else:
        print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
