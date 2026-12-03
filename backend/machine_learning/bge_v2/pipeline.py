"""Orquestra busca BGE e auditoria do novo dataset sem executar Slurm."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = (42, 52, 62)
STAGES = ("architecture", "capacity", "optimizer")


def configure(run_root: Path) -> Path:
    root = run_root.expanduser().resolve()
    if not (root / "dataset_manifest.json").is_file():
        raise FileNotFoundError(f"Dataset preparado ausente: {root / 'dataset_manifest.json'}")
    os.environ["HORUS_BGE_V2_ROOT"] = str(root)
    os.environ["HORUS_DATASETS_ROOT"] = str(root / "datasets")
    os.environ["HORUS_EXPERIMENT_ROOT"] = str(root / "results")
    return root


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_audit(root: Path) -> dict:
    from machine_learning.data import get_shared_split_indices

    columns = ["id", "label", "dataset_origin", "semantic_origin", "origin", "parent_id",
               "auxiliary", "content_type", "interaction_type", "quality_status",
               "training_eligible", "category", "subcategory", "scenario", "n_messages"]
    train = pd.read_parquet(root / "datasets/dataset_train/processed/messages_transformer/bge_chunks.parquet", columns=columns)
    external = pd.read_parquet(root / "datasets/dataset_validation/processed/messages_transformer/bge_chunks.parquet", columns=columns)
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if len(train) != manifest["train"]["records"] or len(external) != manifest["validation"]["records"]:
        raise ValueError("Contagem dos Parquets diverge do manifesto do dataset")
    indices = get_shared_split_indices("transformer", train.id.to_numpy(str), train.label.to_numpy(int), seed=42)
    partitions = {"train": train.iloc[indices[0]], "internal_validation": train.iloc[indices[1]],
                  "test_internal": train.iloc[indices[2]], "validation_external": external}
    fields = ["label", "dataset_origin", "semantic_origin", "origin", "auxiliary",
              "content_type", "interaction_type", "quality_status", "training_eligible",
              "category", "subcategory", "scenario"]
    distributions = {}
    for name, frame in partitions.items():
        distributions[name] = {field: frame[field].fillna("Unknown").astype(str).value_counts().to_dict()
                               for field in fields}
    parent_splits = {}
    for name, frame in partitions.items():
        if name == "validation_external":
            continue
        for row in frame.itertuples(index=False):
            family_key = str(row.parent_id) if pd.notna(row.parent_id) else str(row.id)
            parent_splits.setdefault(family_key, set()).add(name)
    crossing = sorted(parent for parent, names in parent_splits.items() if len(names) > 1)
    split_manifest = root / "results/protocol/transformer_split_manifest.json"
    split_hash = hashlib.sha256(split_manifest.read_bytes()).hexdigest()
    report = {
        "seed": 42, "policy": "70/10/20 aleatório por registro, estratificado apenas por label",
        "dataset_sha256": {name: manifest[name]["source_sha256"] for name in ("train", "validation")},
        "split_manifest_sha256": split_hash,
        "counts": {name: len(frame) for name, frame in partitions.items()},
        "distributions": distributions,
        "related_parent_ids_crossing_partitions": crossing,
        "related_parent_ids_crossing_count": len(crossing),
        "over_100_turns": {name: int((frame.n_messages > 100).sum()) for name, frame in partitions.items()},
    }
    _atomic_json(root / "results/protocol/dataset_audit.json", report)
    return report


def _winner(root: Path, stage: str) -> dict:
    path = root / "results/transformer/search/bge" / f"{stage}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Etapa anterior não consolidada: {path}")
    return json.loads(path.read_text(encoding="utf-8"))["winner"]["config"]


def stage_configs(root: Path, stage: str) -> list[dict]:
    base = {"embedding": "bge", "lr": 1e-6}
    if stage == "architecture":
        return [{**base, "num_heads": heads, "num_layers": layers, "hidden_dim": 128,
                 "dropout": 0.1, "batch_size": 32, "optimizer_name": "adamw", "weight_decay": 1e-4}
                for heads, layers in itertools.product((2, 4, 8), (1, 2, 3, 4))]
    if stage == "capacity":
        prior = _winner(root, "architecture")
        return [{**base, "num_heads": prior["num_heads"], "num_layers": prior["num_layers"],
                 "hidden_dim": hidden, "dropout": dropout, "batch_size": batch,
                 "optimizer_name": "adamw", "weight_decay": 1e-4}
                for hidden, dropout, batch in itertools.product((128, 256, 512), (0.1, 0.2, 0.3), (16, 32))]
    if stage == "optimizer":
        prior = _winner(root, "capacity")
        return [{**base, "num_heads": prior["num_heads"], "num_layers": prior["num_layers"],
                 "hidden_dim": prior["hidden_dim"], "dropout": prior["dropout"],
                 "batch_size": prior["batch_size"], "optimizer_name": optimizer,
                 "weight_decay": decay}
                for optimizer, decay in (("adam", 0.0), ("adamw", 1e-4), ("adamw", 1e-2))]
    raise ValueError(f"Etapa inválida: {stage}")


def search_task(root: Path, stage: str, index: int) -> dict:
    from machine_learning.cache import ModelCache
    from machine_learning.transformer.runner import train_transformer_candidate

    configs = stage_configs(root, stage)
    if index < 0 or index >= len(configs):
        raise IndexError(f"Índice {index} fora da etapa {stage} ({len(configs)} tarefas)")
    result = train_transformer_candidate(stage=stage, **configs[index])
    artifact = Path(ModelCache.artifacts_dir("transformer", result["run_id"]))
    result["artifact_sha256"] = {
        name: _sha256(artifact / name) for name in ("model.pth", "metrics.json")
    }
    _atomic_json(root / "results/transformer/search/bge/tasks" / stage / f"{index:03d}.json", result)
    return result


def search_collect(root: Path, stage: str) -> dict:
    from machine_learning.cache import ModelCache
    from machine_learning.transformer.runner import _candidate_sort_key

    configs = stage_configs(root, stage)
    candidates = []
    for index in range(len(configs)):
        path = root / "results/transformer/search/bge/tasks" / stage / f"{index:03d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Candidato ausente: {path}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["config"]["stage"] != stage:
            raise ValueError(f"Etapa divergente: {path}")
        expected = configs[index]
        for key, value in expected.items():
            actual_key = "optimizer" if key == "optimizer_name" else key
            if row["config"].get(actual_key) != value:
                raise ValueError(f"Configuração divergente em {path}: {actual_key}")
        artifact = Path(ModelCache.artifacts_dir("transformer", row["run_id"]))
        if not (artifact / "model.pth").is_file() or not (artifact / "metrics.json").is_file():
            raise FileNotFoundError(f"Artefatos de candidato incompletos: {artifact}")
        for name, digest in row.get("artifact_sha256", {}).items():
            if _sha256(artifact / name) != digest:
                raise ValueError(f"Checksum inválido: {artifact / name}")
        candidates.append(row)
    candidates.sort(key=_candidate_sort_key)
    summary = {"name": stage, "candidates": candidates, "winner": candidates[0]}
    _atomic_json(root / "results/transformer/search/bge" / f"{stage}.json", summary)
    if stage == "optimizer":
        stages = [json.loads((root / "results/transformer/search/bge" / f"{name}.json").read_text(encoding="utf-8"))
                  for name in STAGES]
        _atomic_json(root / "results/transformer/search/bge/summary.json", {
            "protocol_version": 3, "embedding": "bge", "selection_metric": "internal_val_f1_macro",
            "stages": stages, "winner": stages[-1]["winner"],
        })
    return summary


def finalist_task(root: Path, seed: int) -> dict:
    from machine_learning.cache import ModelCache, _run_id
    from machine_learning.transformer.runner import train_transformer

    if seed not in SEEDS:
        raise ValueError(f"Seed inválida: {seed}")
    winner = _winner(root, "optimizer")
    result = train_transformer(
        embedding="bge", num_epochs=100, lr=winner["lr"], batch_size=winner["batch_size"],
        num_heads=winner["num_heads"], num_layers=winner["num_layers"],
        hidden_dim=winner["hidden_dim"], dropout=winner["dropout"],
        optimizer_name=winner["optimizer"], weight_decay=winner["weight_decay"],
        seed=seed, split_seed=42, patience=8, min_delta=1e-4,
        scheduler_patience=3, min_lr=1e-7, mixed_precision=True, gradient_clip=1.0,
    )
    run_id = _run_id(result.config)
    metrics = ModelCache.load_metrics("transformer", run_id)
    row = {"seed": seed, "run_id": run_id, "test": metrics["test"], "validation": metrics["val"]}
    artifact = Path(ModelCache.artifacts_dir("transformer", run_id))
    row["artifact_sha256"] = {
        name: _sha256(artifact / name) for name in ("model.pth", "metrics.json")
    }
    _atomic_json(root / "results/transformer/finalists/bge/tasks" / f"seed-{seed}.json", row)
    return row


def finalist_collect(root: Path) -> dict:
    from machine_learning.cache import ModelCache

    rows = []
    for seed in SEEDS:
        path = root / "results/transformer/finalists/bge/tasks" / f"seed-{seed}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        row = json.loads(path.read_text(encoding="utf-8"))
        run_dir = Path(ModelCache.artifacts_dir("transformer", row["run_id"]))
        required = [run_dir / "model.pth", run_dir / "metrics.json"] + [
            run_dir / f"predictions_{split}.npz" for split in ("internal_validation", "test_internal", "validation")
        ]
        if any(not path.is_file() for path in required):
            raise FileNotFoundError(f"Finalista incompleto: {run_dir}")
        for name, digest in row.get("artifact_sha256", {}).items():
            if _sha256(run_dir / name) != digest:
                raise ValueError(f"Checksum inválido: {run_dir / name}")
        rows.append(row)
    winner = _winner(root, "optimizer")
    summary = {"protocol_version": 3, "embedding": "bge", "configuration": winner, "seeds": rows}
    for split, key in (("test", "test"), ("val", "validation")):
        values = np.asarray([row[key]["f1_macro"] for row in rows], dtype=float)
        summary[f"{split}_f1_macro_mean"] = float(values.mean())
        summary[f"{split}_f1_macro_std"] = float(values.std())
    summary["val_pr_auc_mean"] = float(np.mean([row["validation"]["pr_auc"] for row in rows]))
    summary["val_recall_scam_mean"] = float(np.mean([row["validation"]["recall_scam"] for row in rows]))
    _atomic_json(root / "results/transformer/finalists/bge/summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("action", choices=("split-audit", "search-task", "search-collect", "finalist-task", "finalist-collect"))
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--index", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    root = configure(args.run_root)
    if args.action == "split-audit":
        result = split_audit(root)
    elif args.action == "search-task":
        result = search_task(root, args.stage, args.index)
    elif args.action == "search-collect":
        result = search_collect(root, args.stage)
    elif args.action == "finalist-task":
        result = finalist_task(root, args.seed)
    else:
        result = finalist_collect(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
