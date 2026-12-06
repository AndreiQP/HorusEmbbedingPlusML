"""Diagnóstico retomável da contribuição das fontes para o Transformer BGE."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import SEEDS, _atomic_json, _sha256, configure


SOURCES = (
    "Fraud-R1", "MultiWOZ", "Rockenzo", "Scam-and-non-scam",
    "TeleAntiFraud", "ai-agentic", "generated",
)
EXCLUSIONS = tuple((source,) for source in SOURCES) + (("TeleAntiFraud", "Fraud-R1"),)
CONTROL_SEEDS = (7301, 7302, 7303)
SCHEMA_VERSION = 1
RESULTS_RELATIVE = Path("results/bge_v2/source_ablation/v1")


def _configure(root: Path) -> Path:
    root = configure(root)
    # machine_learning.__init__ importa data/cache antes da CLI configurar o run.
    from machine_learning import cache, data

    data._DATASETS_ROOT = str(root / "datasets")
    cache._EXPERIMENT_RESULTS_DIR = str(root / "results")
    return root


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _study_root(root: Path) -> Path:
    return root / RESULTS_RELATIVE


def _source_path(root: Path, split: str) -> Path:
    folder = "dataset_train" if split == "train" else "dataset_validation"
    return root / "datasets" / folder / "processed/messages_transformer/bge_chunks.parquet"


def _metadata(root: Path, split: str) -> pd.DataFrame:
    frame = pd.read_parquet(_source_path(root, split), columns=["id", "label", "dataset_origin"])
    frame["id"] = frame.id.astype(str)
    if frame.id.duplicated().any() or not frame.label.isin([0, 1]).all():
        raise ValueError(f"IDs ou rótulos inválidos: {split}")
    if frame.dataset_origin.isna().any():
        raise ValueError(f"dataset_origin ausente: {split}")
    return frame


def _split_ids(root: Path) -> dict[str, list[str]]:
    path = root / "results/protocol/transformer_split_manifest.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    return {
        "train": list(map(str, split["train_ids"])),
        "internal_validation": list(map(str, split["internal_validation_ids"])),
        "test_internal": list(map(str, split["test_ids"])),
    }


def _validate_split(frame: pd.DataFrame, split: dict[str, list[str]]) -> None:
    partitions = [set(ids) for ids in split.values()]
    if any(len(ids) != len(partition) for ids, partition in zip(split.values(), partitions)):
        raise ValueError("IDs duplicados no manifesto do split")
    if set.union(*partitions) != set(frame.id) or any(
        partitions[i] & partitions[j] for i in range(3) for j in range(i + 1, 3)
    ):
        raise ValueError("Split não cobre o treino de modo disjunto")


def _mask(exclusion: tuple[str, ...], train: pd.DataFrame, control_seed: int | None) -> dict:
    selected = train[train.dataset_origin.isin(exclusion)]
    counts = {str(label): int(selected.label.eq(label).sum()) for label in (0, 1)}
    if control_seed is None:
        removed = selected.id.astype(str).tolist()
    else:
        rng = np.random.default_rng(control_seed)
        removed = []
        for label in (0, 1):
            pool = train.loc[train.label.eq(label), "id"].to_numpy(str)
            removed.extend(rng.choice(pool, size=counts[str(label)], replace=False).tolist())
    removed = sorted(removed)
    removed_set = set(removed)
    included = [sample_id for sample_id in train.id.astype(str) if sample_id not in removed_set]
    if not included or len(removed) != sum(counts.values()):
        raise ValueError(f"Máscara inválida: {exclusion}, controle={control_seed}")
    key = "+".join(source.lower().replace("-", "_") for source in exclusion)
    mask_id = f"drop_{key}" if control_seed is None else f"control_{key}_{control_seed}"
    return {
        "mask_id": mask_id, "excluded_sources": list(exclusion),
        "kind": "ablation" if control_seed is None else "control",
        "control_seed": control_seed, "removed_by_label": counts,
        "removed_ids": removed, "removed_ids_sha256": _digest(removed),
        "train_ids_sha256": _digest(included), "train_count": len(included),
    }


def prepare(root: Path) -> dict:
    root = _configure(root)
    destination = _study_root(root)
    train_frame = _metadata(root, "train")
    external = _metadata(root, "validation")
    dataset = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if len(train_frame) != dataset["train"]["records"] or len(external) != dataset["validation"]["records"]:
        raise ValueError("Contagens divergentes do manifesto do dataset")
    split = _split_ids(root)
    _validate_split(train_frame, split)
    observed = set(train_frame.dataset_origin.astype(str))
    if observed != set(SOURCES):
        raise ValueError(f"Fontes inesperadas: ausentes={set(SOURCES)-observed}, extras={observed-set(SOURCES)}")
    train = train_frame.set_index("id").loc[split["train"]].reset_index()
    masks: list[dict] = []
    for exclusion in EXCLUSIONS:
        masks.append(_mask(exclusion, train, None))
        masks.extend(_mask(exclusion, train, seed) for seed in CONTROL_SEEDS)
    tasks = []
    for mask in masks:
        for seed in SEEDS:
            tasks.append({"index": len(tasks), "mask_id": mask["mask_id"], "seed": seed})
    finalist_path = root / "results/transformer/finalists/bge/summary.json"
    finalist = json.loads(finalist_path.read_text(encoding="utf-8"))
    if {int(row["seed"]) for row in finalist["seeds"]} != set(SEEDS):
        raise ValueError("Finalistas BGE incompletos")
    fingerprint = {
        "schema_version": SCHEMA_VERSION,
        "source_sha256": {name: dataset[name]["source_sha256"] for name in ("train", "validation")},
        "parquet_sha256": {name: dataset[name]["parquet_sha256"] for name in ("train", "validation")},
        "parquet_stat": {name: {
            "bytes": _source_path(root, name).stat().st_size,
            "mtime_ns": _source_path(root, name).stat().st_mtime_ns,
        } for name in ("train", "validation")},
        "split_manifest_sha256": _sha256(root / "results/protocol/transformer_split_manifest.json"),
        "finalist_summary_sha256": _sha256(finalist_path),
        "configuration_sha256": _digest(finalist["configuration"]),
        "train_ids_sha256": _digest(split["train"]),
        "internal_validation_ids_sha256": _digest(split["internal_validation"]),
        "test_internal_ids_sha256": _digest(split["test_internal"]),
        "external_ids_sha256": _digest(external.id.astype(str).tolist()),
        "masks_sha256": _digest(masks),
    }
    manifest = {
        **fingerprint, "study_hash": _digest(fingerprint),
        "sources": list(SOURCES), "control_seeds": list(CONTROL_SEEDS),
        "seeds": list(SEEDS), "train_count": len(train), "external_count": len(external),
        "masks": masks, "tasks": tasks,
    }
    path = destination / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(f"Manifesto divergente; use outro namespace: {path}")
        return manifest
    for name in ("train", "validation"):
        source = _source_path(root, name)
        if _sha256(source) != fingerprint["parquet_sha256"][name]:
            raise ValueError(f"Checksum do Parquet divergente: {source}")
    _atomic_json(path, manifest)
    return manifest


def _manifest(root: Path) -> dict:
    root = _configure(root)
    path = _study_root(root) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or len(manifest.get("tasks", [])) != 96:
        raise ValueError("Manifesto de ablação inválido")
    return manifest


def _task_dir(root: Path, index: int) -> Path:
    return _study_root(root) / "tasks" / f"{index:03d}"


def _complete_task(directory: Path, study_hash: str, task: dict) -> bool:
    marker_path = directory / "complete.json"
    if not marker_path.exists():
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("study_hash") != study_hash or marker.get("task") != task:
        raise ValueError(f"Cache de tarefa pertence a outro estudo: {directory}")
    required = {"model.pth", "metrics.json", "history.csv", "selection.json",
                "predictions_internal_validation.npz",
                "predictions_test_internal.npz", "predictions_validation.npz"}
    if set(marker.get("checksums", {})) != required:
        raise ValueError(f"Arquivos incompletos no cache: {directory}")
    for name, digest in marker["checksums"].items():
        path = directory / name
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"Cache corrompido: {path}")
    return True


def _atomic_torch_save(path: Path, payload: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_predictions(path: Path, ids: np.ndarray, labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temporary, sample_ids=ids.astype(str), y_true=labels.astype(int),
                            y_pred=predictions.astype(int), y_prob=probabilities.astype(np.float32))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if not len(labels):
        raise ValueError("Cohort vazio")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    both = len(np.unique(labels)) == 2
    return {
        "n": len(labels), "ham": int((labels == 0).sum()), "scam": int((labels == 1).sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)) if both else None,
        "f1_scam": float(f1_score(labels, predictions, pos_label=1, zero_division=0)) if (labels == 1).any() else None,
        "precision_scam": float(precision_score(labels, predictions, pos_label=1, zero_division=0)) if (predictions == 1).any() else None,
        "recall_scam": float(recall_score(labels, predictions, pos_label=1, zero_division=0)) if (labels == 1).any() else None,
        "pr_auc": float(average_precision_score(labels, probabilities)) if both else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if both else None,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
    }


def _limited(indices: list[int], labels: np.ndarray, per_label: int | None) -> list[int]:
    if per_label is None:
        return indices
    counts = {0: 0, 1: 0}
    selected = []
    for index in indices:
        label = int(labels[index])
        if counts[label] < per_label:
            selected.append(index)
            counts[label] += 1
    if min(counts.values()) == 0:
        raise ValueError(f"Smoke sem ambas as classes: {counts}")
    return selected


def run_task(root: Path, index: int, *, smoke: bool = False) -> dict:
    import torch

    from machine_learning.data import load_sequence_embeddings
    from machine_learning.transformer.runner import (
        TransformerScamClassifier, _evaluate_dl, _make_single_dataloader,
        _train_transformer_loop,
    )

    manifest = prepare(root)
    if not 0 <= index < len(manifest["tasks"]):
        raise IndexError(f"Tarefa fora do array: {index}")
    task = manifest["tasks"][index]
    mask = next(row for row in manifest["masks"] if row["mask_id"] == task["mask_id"])
    destination = (_study_root(root) / "smoke" / "tasks" / f"{index:03d}") if smoke else _task_dir(root, index)
    study_hash = _digest([manifest["study_hash"], "smoke" if smoke else "full"])
    if _complete_task(destination, study_hash, task):
        return json.loads((destination / "metrics.json").read_text(encoding="utf-8"))

    sequences, labels, ids = load_sequence_embeddings("train", "bge", return_ids=True)
    labels = np.asarray(labels, dtype=int)
    ids = np.asarray(ids).astype(str)
    metadata = _metadata(root, "train")
    if not np.array_equal(ids, metadata.id.to_numpy(str)) or not np.array_equal(labels, metadata.label.to_numpy(int)):
        raise ValueError("Embeddings BGE desalinhados com metadados de treino")
    split = _split_ids(root)
    by_id = {sample_id: position for position, sample_id in enumerate(ids)}
    excluded = set(mask["removed_ids"])
    train_ids = [sample_id for sample_id in split["train"] if sample_id not in excluded]
    if _digest(train_ids) != mask["train_ids_sha256"] or _digest(sorted(excluded)) != mask["removed_ids_sha256"]:
        raise ValueError("Máscara de treino divergente")
    train_indices = [by_id[sample_id] for sample_id in train_ids]
    val_indices = [by_id[sample_id] for sample_id in split["internal_validation"]]
    test_indices = [by_id[sample_id] for sample_id in split["test_internal"]]
    if len(train_indices) != mask["train_count"]:
        raise ValueError("Contagem de treino divergente")

    external_sequences, external_labels, external_ids = load_sequence_embeddings(
        "validation", "bge", return_ids=True,
    )
    external_labels = np.asarray(external_labels, dtype=int)
    external_ids = np.asarray(external_ids).astype(str)
    external_meta = _metadata(root, "validation")
    if not np.array_equal(external_ids, external_meta.id.to_numpy(str)) or not np.array_equal(
        external_labels, external_meta.label.to_numpy(int)
    ) or _digest(external_ids.tolist()) != manifest["external_ids_sha256"]:
        raise ValueError("Validação externa desalinhada")

    if smoke:
        train_indices = _limited(train_indices, labels, 32)
        val_indices = _limited(val_indices, labels, 8)
        test_indices = _limited(test_indices, labels, 8)
        external_indices = _limited(list(range(len(external_ids))), external_labels, 8)
    else:
        external_indices = list(range(len(external_ids)))
    finalist = json.loads((root / "results/transformer/finalists/bge/summary.json").read_text(encoding="utf-8"))
    config = finalist["configuration"]
    seed = int(task["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerScamClassifier(
        embedding_dim=1024, num_heads=config["num_heads"], num_layers=config["num_layers"],
        hidden_dim=config["hidden_dim"], dropout=config["dropout"],
    ).to(device)

    def loader(source, source_labels, positions, *, shuffle=False):
        return _make_single_dataloader(
            [source[i] for i in positions], source_labels[positions],
            batch_size=config["batch_size"], shuffle=shuffle,
        )

    train_dl = loader(sequences, labels, train_indices, shuffle=True)
    val_dl = loader(sequences, labels, val_indices)
    test_dl = loader(sequences, labels, test_indices)
    external_dl = loader(external_sequences, external_labels, external_indices)
    model, best_state, history = _train_transformer_loop(
        model, train_dl, val_dl, 1 if smoke else 100, config["lr"], device,
        optimizer_name=config["optimizer"], weight_decay=config["weight_decay"],
        patience=8, min_delta=1e-4, scheduler_patience=3, min_lr=1e-7,
        mixed_precision=True, gradient_clip=1.0,
    )
    model.load_state_dict(best_state)
    outputs = {}
    for name, data_loader, sample_ids in (
        ("internal_validation", val_dl, ids[val_indices]),
        ("test_internal", test_dl, ids[test_indices]),
        ("validation", external_dl, external_ids[external_indices]),
    ):
        y_true, y_pred, y_prob = _evaluate_dl(model, data_loader, device)
        outputs[name] = (sample_ids, y_true, y_pred, y_prob)
    external_source_by_id = dict(zip(external_meta.id, external_meta.dataset_origin))
    source_by_id = dict(zip(metadata.id, metadata.dataset_origin))
    metrics = {
        "study_hash": study_hash, "task": task, "mask_id": mask["mask_id"],
        "kind": mask["kind"], "excluded_sources": mask["excluded_sources"],
        "control_seed": mask["control_seed"], "removed_by_label": mask["removed_by_label"],
        "train_count": len(train_indices), "best_epoch": int(history.attrs.get("best_epoch", 0)),
        "splits": {}, "external_by_source": {}, "internal_test_by_source": {},
    }
    for name, (_, y_true, y_pred, y_prob) in outputs.items():
        metrics["splits"][name] = _metrics(y_true, y_pred, y_prob)
    for name, key, source_map in (
        ("validation", "external_by_source", external_source_by_id),
        ("test_internal", "internal_test_by_source", source_by_id),
    ):
        sample_ids, y_true, y_pred, y_prob = outputs[name]
        sources = np.asarray([source_map[sample_id] for sample_id in sample_ids])
        for source in sorted(set(sources)):
            chosen = sources == source
            metrics[key][source] = _metrics(y_true[chosen], y_pred[chosen], y_prob[chosen])

    destination.mkdir(parents=True, exist_ok=True)
    _atomic_json(destination / "selection.json", {
        "task": task, "mask": mask, "train_ids": train_ids,
        "train_ids_sha256": _digest(train_ids),
        "source_sha256": manifest["source_sha256"],
        "parquet_sha256": manifest["parquet_sha256"],
        "split_manifest_sha256": manifest["split_manifest_sha256"],
        "configuration_sha256": _digest(config),
    })
    checkpoint = destination / "model.pth"
    _atomic_torch_save(checkpoint, {
        "state_dict": model.to("cpu").state_dict(), "config": config,
        "study_hash": study_hash, "task": task, "train_ids_sha256": mask["train_ids_sha256"],
    })
    for name, (sample_ids, y_true, y_pred, y_prob) in outputs.items():
        _atomic_predictions(destination / f"predictions_{name}.npz", sample_ids, y_true, y_pred, y_prob)
    _atomic_json(destination / "metrics.json", metrics)
    history_path = destination / "history.csv"
    temporary = history_path.with_name(f".{history_path.name}.{os.getpid()}.tmp")
    try:
        history.to_csv(temporary, index=False)
        os.replace(temporary, history_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    files = ["model.pth", "metrics.json", "history.csv", "selection.json",
             *(f"predictions_{name}.npz" for name in outputs)]
    _atomic_json(destination / "complete.json", {
        "study_hash": study_hash, "task": task,
        "checksums": {name: _sha256(destination / name) for name in files},
    })
    return metrics


def _metric_rows(metrics: dict) -> list[dict]:
    common = {
        "index": metrics["task"]["index"], "seed": metrics["task"]["seed"],
        "mask_id": metrics["mask_id"], "kind": metrics["kind"],
        "excluded_sources": "+".join(metrics["excluded_sources"]),
        "control_seed": metrics["control_seed"],
    }
    rows = []
    for split, values in metrics["splits"].items():
        rows.append({**common, "split": split, "cohort_source": "all", **values})
    for field, split in (("external_by_source", "validation"), ("internal_test_by_source", "test_internal")):
        for source, values in metrics[field].items():
            rows.append({**common, "split": split, "cohort_source": source, **values})
    return rows


def _baseline_rows(root: Path) -> list[dict]:
    from machine_learning.cache import ModelCache

    finalist = json.loads((root / "results/transformer/finalists/bge/summary.json").read_text(encoding="utf-8"))
    metadata = {
        "validation": _metadata(root, "validation"),
        "test_internal": _metadata(root, "train"),
    }
    split_manifest = _split_ids(root)
    rows = []
    for finalist_row in finalist["seeds"]:
        seed = int(finalist_row["seed"])
        for split in ("internal_validation", "test_internal", "validation"):
            bundle = ModelCache.load_prediction_bundle("transformer", finalist_row["run_id"], split)
            ids = bundle["sample_ids"].astype(str)
            y_true = bundle["y_true"].astype(int)
            y_pred = bundle["y_pred"].astype(int)
            y_prob = bundle["y_prob"].astype(float)
            expected_ids = (
                metadata["validation"].id.to_numpy(str) if split == "validation"
                else np.asarray(split_manifest[split]).astype(str)
            )
            if not np.array_equal(ids, expected_ids):
                raise ValueError(f"IDs do baseline desalinhados: {split}, seed={seed}")
            common = {
                "index": -1, "seed": seed, "mask_id": "baseline", "kind": "baseline",
                "excluded_sources": "", "control_seed": None, "split": split,
            }
            rows.append({**common, "cohort_source": "all", **_metrics(y_true, y_pred, y_prob)})
            if split == "internal_validation":
                continue
            lookup = metadata[split].set_index("id")
            if not set(ids).issubset(set(lookup.index)) or not np.array_equal(
                y_true, lookup.loc[ids, "label"].to_numpy(int)
            ):
                raise ValueError(f"Baseline desalinhada: {split}, seed={seed}")
            sources = lookup.loc[ids, "dataset_origin"].to_numpy(str)
            for source in sorted(set(sources)):
                selected = sources == source
                rows.append({
                    **common, "cohort_source": source,
                    **_metrics(y_true[selected], y_pred[selected], y_prob[selected]),
                })
    return rows


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _comparisons(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = ("f1_macro", "f1_scam", "precision_scam", "recall_scam", "pr_auc", "roc_auc", "accuracy")
    keys = ("seed", "split", "cohort_source")
    baseline = frame[frame.kind.eq("baseline")].set_index(list(keys))
    controls = frame[frame.kind.eq("control")]
    rows = []
    for row in frame[frame.kind.eq("ablation")].itertuples(index=False):
        selected = controls[
            controls.seed.eq(row.seed) & controls.split.eq(row.split)
            & controls.cohort_source.eq(row.cohort_source)
            & controls.excluded_sources.eq(row.excluded_sources)
        ]
        if len(selected) != len(CONTROL_SEEDS):
            raise ValueError(f"Controles ausentes: {row.excluded_sources}, seed={row.seed}")
        base = baseline.loc[(row.seed, row.split, row.cohort_source)]
        result = {
            "seed": row.seed, "split": row.split, "cohort_source": row.cohort_source,
            "excluded_sources": row.excluded_sources, "n": row.n,
        }
        for metric in metrics:
            value = getattr(row, metric)
            control_values = pd.to_numeric(selected[metric], errors="coerce")
            baseline_value = base[metric]
            control_mean = control_values.mean() if control_values.notna().all() else np.nan
            result[f"{metric}_ablation"] = value
            result[f"{metric}_baseline"] = baseline_value
            result[f"{metric}_control_mean"] = control_mean
            result[f"{metric}_delta_baseline"] = value - baseline_value if pd.notna(value) and pd.notna(baseline_value) else np.nan
            result[f"{metric}_adjusted_gain"] = value - control_mean if pd.notna(value) and pd.notna(control_mean) else np.nan
        rows.append(result)
    by_seed = pd.DataFrame(rows)
    numeric = [column for column in by_seed if column.endswith(("_ablation", "_baseline", "_control_mean", "_delta_baseline", "_adjusted_gain"))]
    summary = by_seed.groupby(["split", "cohort_source", "excluded_sources"], as_index=False)[numeric].agg(["mean", "std"])
    summary.columns = ["_".join(str(part) for part in name if part) if isinstance(name, tuple) else name for name in summary.columns]
    return by_seed, summary


def collect(root: Path) -> dict:
    root = _configure(root)
    manifest = prepare(root)
    task_rows = []
    study_hash = _digest([manifest["study_hash"], "full"])
    missing = []
    for task in manifest["tasks"]:
        directory = _task_dir(root, task["index"])
        if not _complete_task(directory, study_hash, task):
            missing.append(task["index"])
            continue
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if metrics["study_hash"] != study_hash or metrics["task"] != task:
            raise ValueError(f"Métricas desalinhadas: {directory}")
        task_rows.extend(_metric_rows(metrics))
    if missing:
        raise RuntimeError(f"Tarefas incompletas ({len(missing)}/96): {missing}")
    frame = pd.DataFrame([*_baseline_rows(root), *task_rows])
    by_seed, summary = _comparisons(frame)
    destination = _study_root(root) / "aggregates"
    _atomic_csv(destination / "metrics.csv", frame)
    _atomic_csv(destination / "comparison_by_seed.csv", by_seed)
    _atomic_csv(destination / "comparison_summary.csv", summary)
    result = {
        "status": "complete", "study_hash": manifest["study_hash"],
        "task_count": len(manifest["tasks"]), "completed_tasks": len(manifest["tasks"]),
        "cache_policy": "verified_sha256", "diagnostic_only": True,
        "checksums": {
            name: _sha256(destination / name) for name in
            ("metrics.csv", "comparison_by_seed.csv", "comparison_summary.csv")
        },
    }
    _atomic_json(destination / "complete.json", result)
    return result


def pending(root: Path) -> list[int]:
    manifest = prepare(root)
    study_hash = _digest([manifest["study_hash"], "full"])
    return [
        task["index"] for task in manifest["tasks"]
        if not _complete_task(_task_dir(root, task["index"]), study_hash, task)
    ]


def smoke(root: Path) -> dict:
    manifest = prepare(root)
    smoke_hash = _digest([manifest["study_hash"], "smoke"])
    for index in (0, 3):
        run_task(root, index, smoke=True)
        task = manifest["tasks"][index]
        if not _complete_task(_study_root(root) / "smoke" / "tasks" / f"{index:03d}", smoke_hash, task):
            raise RuntimeError(f"Smoke incompleto: tarefa {index}")
    result = {
        "status": "passed", "study_hash": manifest["study_hash"],
        "task_indices": [0, 3], "policy": "one_epoch_small_real_vectors",
    }
    _atomic_json(_study_root(root) / "smoke" / "complete.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "task", "collect", "smoke", "pending"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args()
    if args.action == "prepare":
        manifest = prepare(args.run_root)
        result = {"study_hash": manifest["study_hash"], "masks": len(manifest["masks"]),
                  "tasks": len(manifest["tasks"]), "train_count": manifest["train_count"],
                  "external_count": manifest["external_count"]}
    elif args.action == "task":
        if args.index is None:
            parser.error("task exige --index")
        result = run_task(args.run_root, args.index)
    elif args.action == "collect":
        result = collect(args.run_root)
    elif args.action == "pending":
        result = pending(args.run_root)
    else:
        result = smoke(args.run_root)
    if args.action == "pending" and args.format == "csv":
        print(",".join(map(str, result)))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
