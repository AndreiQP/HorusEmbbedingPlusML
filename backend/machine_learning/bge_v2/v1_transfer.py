"""Evaluate frozen BGE v1 finalists on the new external validation set."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .pipeline import _atomic_json, _sha256
from .source_ablation import _metrics


SEEDS = (42, 52, 62)
RELATIVE = Path("results/bge_v2/v1_transfer/v1")
META = ("id", "label", "dataset_origin", "category", "subcategory", "scenario",
        "semantic_origin", "origin", "quality_status", "n_messages")


def paths(run_root: Path, old_results: Path) -> tuple[Path, Path, Path, Path]:
    root = run_root.expanduser().resolve()
    old = old_results.expanduser().resolve()
    return (root / RELATIVE, old / "transformer/finalists/bge/summary.json",
            root / "results/transformer/finalists/bge/summary.json",
            root / "datasets/dataset_validation/processed/messages_transformer/bge_chunks.parquet")


def _references(run_root: Path, old_results: Path) -> dict:
    run_root = run_root.expanduser().resolve()
    old_results = old_results.expanduser().resolve()
    study, old_path, new_path, validation = paths(run_root, old_results)
    dataset_path = run_root / "dataset_manifest.json"
    for path in (old_path, new_path, validation, dataset_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    old = json.loads(old_path.read_text(encoding="utf-8"))
    new = json.loads(new_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if old.get("embedding") != "bge" or new.get("embedding") != "bge":
        raise ValueError("As duas referências precisam ser finalistas BGE")
    if {int(s["seed"]) for s in old["seeds"]} != set(SEEDS):
        raise ValueError("Seeds v1 incompletas")
    if {int(s["seed"]) for s in new["seeds"]} != set(SEEDS):
        raise ValueError("Seeds novas incompletas")
    if dataset["validation"]["records"] != 5257 or dataset["validation"]["dimension"] != 1024:
        raise ValueError("Validação externa incompatível com o protocolo")
    if _sha256(validation) != dataset["validation"]["parquet_sha256"]:
        raise ValueError("Checksum do Parquet de validação diverge do manifesto")
    old_seeds, new_seeds = {}, {}
    for seed in SEEDS:
        old_row = next(row for row in old["seeds"] if int(row["seed"]) == seed)
        new_row = next(row for row in new["seeds"] if int(row["seed"]) == seed)
        checkpoint = old_results / "transformer" / old_row["run_id"] / "model.pth"
        prediction = run_root / "results/transformer" / new_row["run_id"] / "predictions_validation.npz"
        if not checkpoint.is_file() or not prediction.is_file():
            raise FileNotFoundError(f"Checkpoint ou predições ausentes: seed {seed}")
        old_seeds[str(seed)] = {"run_id": old_row["run_id"], "checkpoint": str(checkpoint),
                                "checkpoint_sha256": _sha256(checkpoint)}
        new_seeds[str(seed)] = {"run_id": new_row["run_id"], "predictions": str(prediction),
                                "predictions_sha256": _sha256(prediction)}
    return {"version": 1, "status": "prepared", "old_summary": str(old_path),
            "old_summary_sha256": _sha256(old_path), "old_git_commit": old.get("git_commit"),
            "new_summary": str(new_path), "new_summary_sha256": _sha256(new_path),
            "dataset_manifest_sha256": _sha256(dataset_path),
            "validation_parquet": str(validation),
            "validation_parquet_sha256": dataset["validation"]["parquet_sha256"],
            "validation_source_sha256": dataset["validation"]["source_sha256"],
            "validation_count": 5257, "dimension": 1024, "max_messages": 100,
            "threshold": 0.5, "seeds": list(SEEDS), "old": old_seeds, "new": new_seeds}


def prepare(run_root: Path, old_results: Path) -> dict:
    study = paths(run_root, old_results)[0]
    expected = _references(run_root, old_results)
    marker = study / "manifest.json"
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous != expected:
            raise ValueError(f"Manifesto existente diverge das referências: {marker}")
        return previous
    _atomic_json(marker, expected)
    return expected


def _manifest(study: Path) -> dict:
    path = study / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Execute prepare primeiro: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _task_signature(manifest: dict, seed: int) -> str:
    return _digest({"version": 1, "dataset": manifest["validation_parquet_sha256"],
                    "old": manifest["old"][str(seed)]["checkpoint_sha256"],
                    "new": manifest["new"][str(seed)]["predictions_sha256"],
                    "max_messages": manifest["max_messages"], "threshold": manifest["threshold"]})


def _complete(directory: Path, signature: str) -> bool:
    marker = directory / "complete.json"
    if not marker.is_file():
        return False
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record.get("signature") != signature or record.get("status") != "complete":
        raise ValueError(f"Resultado de outra referência: {directory}")
    for filename, digest in record["checksums"].items():
        if _sha256(directory / filename) != digest:
            raise ValueError(f"Checksum inválido: {directory / filename}")
    return True


def _load_old_model(path: Path, summary_path: Path, device):
    import torch
    from machine_learning.transformer.runner import TransformerScamClassifier

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", summary["configuration"])
    for key in ("num_heads", "num_layers", "hidden_dim", "dropout"):
        if config[key] != summary["configuration"][key]:
            raise ValueError(f"Configuração v1 divergente em {key}")
    model = TransformerScamClassifier(
        embedding_dim=1024, num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]), hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def _predict_batches(model, validation: Path, device, *, limit_per_label: int | None = None) -> pd.DataFrame:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    rows = []
    counts = {0: 0, 1: 0}
    source = pq.ParquetFile(validation)
    for batch in source.iter_batches(batch_size=32, columns=[*META, "text_embedded"]):
        selected = []
        tensors = []
        for row in batch.to_pylist():
            sample_id = str(row["id"])
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Rótulo inválido: {sample_id}")
            if limit_per_label is not None and counts[label] >= limit_per_label:
                continue
            vectors = np.asarray(row["text_embedded"], dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != 1024 or not np.isfinite(vectors).all():
                raise ValueError(f"Embedding inválido: {sample_id}")
            if vectors.shape[0] != row["n_messages"] or vectors.shape[0] < 1:
                raise ValueError(f"Mensagens e vetores desalinhados: {sample_id}")
            selected.append(row)
            tensors.append(torch.from_numpy(vectors[-100:]))
            counts[label] += 1
        if not selected:
            continue
        padded = pad_sequence(tensors, batch_first=True, padding_value=0.0).to(device)
        lengths = torch.tensor([len(t) for t in tensors], device=device)
        mask = torch.arange(padded.shape[1], device=device).unsqueeze(0) >= lengths.unsqueeze(1)
        with torch.inference_mode():
            logits = model(padded, padding_mask=mask).reshape(-1)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy()
        for row, probability in zip(selected, probabilities):
            rows.append({k: row[k] for k in META} | {
                "probability_scam": float(probability), "predicted_label": int(probability >= 0.5)})
        if limit_per_label is not None and min(counts.values()) >= limit_per_label:
            break
    frame = pd.DataFrame(rows)
    if frame.id.duplicated().any():
        raise ValueError("IDs duplicados na validação")
    if limit_per_label is not None and min(counts.values()) != limit_per_label:
        raise ValueError(f"Smoke sem ambas as classes: {counts}")
    return frame


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_task(run_root: Path, old_results: Path, seed: int, *, device: str = "cpu",
             smoke: bool = False) -> dict:
    if seed not in SEEDS:
        raise ValueError(f"Seed inválida: {seed}")
    study = paths(run_root, old_results)[0]
    manifest = _manifest(study)
    if _references(run_root, old_results) != manifest:
        raise ValueError("Referências mudaram após a preparação")
    signature = _task_signature(manifest, seed)
    directory = study / ("smoke" if smoke else "tasks") / f"seed-{seed}"
    if _complete(directory, signature):
        return {"status": "reused", "seed": seed}
    import torch
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível")
    old_ref = manifest["old"][str(seed)]
    checkpoint = Path(old_ref["checkpoint"])
    if _sha256(checkpoint) != old_ref["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint v1 mudou: seed {seed}")
    model = _load_old_model(checkpoint, Path(manifest["old_summary"]), resolved_device)
    frame = _predict_batches(model, Path(manifest["validation_parquet"]), resolved_device,
                             limit_per_label=2 if smoke else None)
    if not smoke and len(frame) != manifest["validation_count"]:
        raise ValueError(f"Cobertura externa incompleta: {len(frame)}")
    destination = directory / "predictions.parquet"
    if destination.exists():
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            frame.to_parquet(temporary, index=False)
            if _sha256(temporary) != _sha256(destination):
                raise ValueError(f"Predições parciais divergentes: {destination}")
        finally:
            if temporary.exists():
                temporary.unlink()
    else:
        _atomic_parquet(frame, destination)
    metrics = _metrics(frame.label.to_numpy(int), frame.predicted_label.to_numpy(int),
                       frame.probability_scam.to_numpy(float))
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        if json.loads(metrics_path.read_text(encoding="utf-8")) != metrics:
            raise ValueError(f"Métricas parciais divergentes: {metrics_path}")
    else:
        _atomic_json(metrics_path, metrics)
    result = {"status": "complete", "seed": seed, "smoke": smoke, "signature": signature,
              "records": len(frame), "device": str(resolved_device),
              "checksums": {p.name: _sha256(p) for p in (destination, metrics_path)}}
    _atomic_json(directory / "complete.json", result)
    return result


def _new_predictions(manifest: dict, seed: int, ids: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    path = Path(manifest["new"][str(seed)]["predictions"])
    if _sha256(path) != manifest["new"][str(seed)]["predictions_sha256"]:
        raise ValueError(f"Predições do finalista novo mudaram: seed {seed}")
    with np.load(path) as bundle:
        frame = pd.DataFrame({"id": bundle["sample_ids"].astype(str),
                              "label": bundle["y_true"].astype(int),
                              "new_prediction": bundle["y_pred"].astype(int),
                              "new_probability_scam": bundle["y_prob"].astype(float)})
    if len(frame) != len(ids) or frame.id.duplicated().any() or set(frame.id) != set(ids):
        raise ValueError(f"IDs do finalista novo desalinhados: seed {seed}")
    by_id = frame.set_index("id").loc[ids]
    if not np.array_equal(by_id.label.to_numpy(int), labels):
        raise ValueError(f"Rótulos do finalista novo desalinhados: seed {seed}")
    return frame


def aggregate(run_root: Path, old_results: Path) -> dict:
    study = paths(run_root, old_results)[0]
    manifest = _manifest(study)
    if _references(run_root, old_results) != manifest:
        raise ValueError("Referências mudaram após a preparação")
    output = study / "aggregates"
    completed = output / "complete.json"
    if completed.exists():
        record = json.loads(completed.read_text(encoding="utf-8"))
        if record.get("status") == "complete" and all(
            _sha256(output / name) == digest for name, digest in record["checksums"].items()
        ):
            return record
        raise ValueError("Agregado existente com checksum inválido")
    paired = []
    metrics_rows = []
    comparison_rows = []
    for seed in SEEDS:
        task = study / "tasks" / f"seed-{seed}"
        if not _complete(task, _task_signature(manifest, seed)):
            raise ValueError(f"Tarefa ausente: seed {seed}")
        old = pd.read_parquet(task / "predictions.parquet")
        if len(old) != manifest["validation_count"]:
            raise ValueError(f"Cobertura v1 incompleta: seed {seed}")
        new = _new_predictions(manifest, seed, old.id.to_numpy(str), old.label.to_numpy(int))
        frame = old.merge(new.drop(columns="label"), on="id", validate="one_to_one")
        frame["seed"] = seed
        frame["length_bucket"] = pd.cut(
            frame.n_messages, bins=[0, 4, 8, 16, 32, 100, np.inf],
            labels=["1-4", "5-8", "9-16", "17-32", "33-100", ">100"],
        ).astype(str)
        frame["old_correct"] = frame.predicted_label.eq(frame.label)
        frame["new_correct"] = frame.new_prediction.eq(frame.label)
        frame["prediction_disagreement"] = frame.predicted_label.ne(frame.new_prediction)
        paired.append(frame)
        cohorts = [("ALL", "ALL", frame)]
        for field in ("dataset_origin", "category", "subcategory", "scenario",
                      "semantic_origin", "origin", "quality_status", "length_bucket"):
            for value, group in frame.groupby(field, dropna=False):
                cohorts.append((field, "Unknown" if pd.isna(value) else str(value), group))
        for field, value, group in cohorts:
            labels = group.label.to_numpy(int)
            old_metrics = _metrics(labels, group.predicted_label.to_numpy(int),
                                   group.probability_scam.to_numpy(float))
            new_metrics = _metrics(labels, group.new_prediction.to_numpy(int),
                                   group.new_probability_scam.to_numpy(float))
            for model_version, result in (("v1_frozen", old_metrics), ("new_finalist", new_metrics)):
                metrics_rows.append({"seed": seed, "split": "validation_external", "cohort_field": field,
                                     "cohort_value": value, "model_version": model_version, **result})
            comparison_rows.append({"seed": seed, "cohort_field": field, "cohort_value": value,
                                    "n": len(group), "ham": int((labels == 0).sum()),
                                    "scam": int((labels == 1).sum()),
                                    "old_correct_new_wrong": int((group.old_correct & ~group.new_correct).sum()),
                                    "old_wrong_new_correct": int((~group.old_correct & group.new_correct).sum()),
                                    "prediction_disagreement": float(group.prediction_disagreement.mean()),
                                    **{f"delta_{name}_new_minus_old": (new_metrics[name] - old_metrics[name]
                                       if new_metrics[name] is not None and old_metrics[name] is not None else None)
                                       for name in ("accuracy", "f1_macro", "f1_scam", "precision_scam",
                                                    "recall_scam", "pr_auc", "roc_auc")}})
    all_predictions = pd.concat(paired, ignore_index=True)
    if len(all_predictions) != 3 * manifest["validation_count"]:
        raise ValueError("Cobertura total incompleta")
    files = {"predictions.parquet": all_predictions,
             "metrics.csv": pd.DataFrame(metrics_rows),
             "paired_comparison.csv": pd.DataFrame(comparison_rows)}
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in files.items():
        target = output / name
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            if name.endswith(".parquet"):
                frame.to_parquet(temporary, index=False)
            else:
                frame.to_csv(temporary, index=False)
            if target.exists():
                if _sha256(target) != _sha256(temporary):
                    raise ValueError(f"Agregado parcial divergente: {target}")
            else:
                os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
    result = {"status": "complete", "seeds": list(SEEDS),
              "validation_count_per_seed": manifest["validation_count"],
              "old_summary_sha256": manifest["old_summary_sha256"],
              "new_summary_sha256": manifest["new_summary_sha256"],
              "validation_parquet_sha256": manifest["validation_parquet_sha256"],
              "checksums": {name: _sha256(output / name) for name in files}}
    _atomic_json(completed, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--old-results", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("action", choices=("prepare", "smoke", "task", "aggregate"))
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.run_root, args.old_results)
    elif args.action == "aggregate":
        result = aggregate(args.run_root, args.old_results)
    else:
        if args.seed is None:
            parser.error("--seed é obrigatório para smoke/task")
        result = run_task(args.run_root, args.old_results, args.seed,
                          device=args.device, smoke=args.action == "smoke")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
