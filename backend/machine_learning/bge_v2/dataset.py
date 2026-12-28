"""Adapta os vetores prontos dos JSONs finais sem chamar qualquer encoder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DIMENSION = 1024
TURN_SEPARATOR = "\x1e"
DEFAULT_COUNTS = {"train": 41913, "validation": 5257}
SCHEMA = pa.schema([
    ("id", pa.string()), ("label", pa.int8()), ("text", pa.string()),
    ("text_embedded", pa.list_(pa.list_(pa.float32()))),
    ("message_ids", pa.list_(pa.string())), ("message_ids_json", pa.string()),
    ("n_messages", pa.int32()),
    ("dataset_origin", pa.string()), ("semantic_origin", pa.string()),
    ("origin", pa.string()), ("source_id", pa.string()),
    ("parent_id", pa.string()), ("auxiliary", pa.bool_()),
    ("content_type", pa.string()), ("interaction_type", pa.string()),
    ("quality_status", pa.string()), ("training_eligible", pa.bool_()),
    ("category", pa.string()), ("subcategory", pa.string()), ("scenario", pa.string()),
    ("metadata_json", pa.string()), ("record_metadata_json", pa.string()),
    ("messages_metadata_json", pa.string()),
])


def stream_json_array(path: Path) -> Iterator[dict]:
    """Parseia um array JSON por blocos, mantendo no máximo um registro no buffer."""
    decoder = json.JSONDecoder()
    digest = hashlib.sha256()
    with path.open("r", encoding="utf-8", newline="") as handle:
        buffer = ""
        position = 0
        eof = False
        started = False
        finished = False
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position == len(buffer) and not eof:
                chunk = handle.read(1 << 20)
                if chunk:
                    digest.update(chunk.encode("utf-8"))
                    buffer = buffer[position:] + chunk
                    position = 0
                    continue
                eof = True
            if position == len(buffer):
                break
            token = buffer[position]
            if not started:
                if token != "[":
                    raise ValueError(f"{path}: esperado array JSON")
                started = True
                position += 1
                continue
            if token == "]":
                finished = True
                position += 1
                if buffer[position:].strip():
                    raise ValueError(f"{path}: conteúdo após array")
                continue
            if finished:
                raise ValueError(f"{path}: conteúdo após array")
            if token == ",":
                position += 1
                continue
            try:
                value, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if eof:
                    raise ValueError(f"{path}: JSON truncado na posição {position}") from None
                chunk = handle.read(1 << 20)
                if chunk:
                    digest.update(chunk.encode("utf-8"))
                    buffer = buffer[position:] + chunk
                    position = 0
                    continue
                eof = True
                continue
            if not isinstance(value, dict):
                raise ValueError(f"{path}: registro não é objeto")
            yield value
            position = end
            if position > (1 << 20):
                buffer = buffer[position:]
                position = 0
        if not started or not finished:
            raise ValueError(f"{path}: array JSON incompleto")
    stream_json_array.last_sha256 = digest.hexdigest()


def _record(row: dict) -> dict:
    sample_id = str(row.get("id") or "<sem id>")
    try:
        if sample_id == "<sem id>":
            raise ValueError("id ausente")
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError("rótulo fora de 0/1")
        messages = row["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages vazio ou inválido")
        if row.get("n_messages") is not None and int(row["n_messages"]) != len(messages):
            raise ValueError("n_messages difere de messages")
        texts, vectors, message_ids = [], [], []
        for index, message in enumerate(messages):
            speaker = message["person"]
            if speaker not in ("Suspect", "Innocent", "Unknown"):
                raise ValueError(f"interlocutor inválido no turno {index}")
            content = message["message_text"]
            if not isinstance(content, str):
                raise ValueError(f"texto inválido no turno {index}")
            if TURN_SEPARATOR in content:
                raise ValueError(f"separador reservado no texto do turno {index}")
            vector = np.asarray(message["message_embedding"], dtype=np.float32)
            if vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
                raise ValueError(f"vetor inválido no turno {index}: shape={vector.shape}")
            texts.append(f"{speaker}: {content}")
            vectors.append(vector.tolist())
            message_ids.append(str(message["message_id"]) if message.get("message_id") is not None
                               else f"{sample_id}:{index}")
        if len(set(message_ids)) != len(message_ids):
            raise ValueError("message_id duplicado")
        metadata = row.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata inválido")
        category = (metadata.get("category") or metadata.get("scenario")
                    or metadata.get("subcategory") or row.get("category"))
        return {
            "id": sample_id, "label": label, "text": TURN_SEPARATOR + TURN_SEPARATOR.join(texts),
            "text_embedded": vectors, "message_ids": message_ids,
            "message_ids_json": json.dumps([message.get("message_id") for message in messages]),
            "n_messages": len(messages),
            "dataset_origin": str(row.get("dataset_origin") or "Unknown"),
            "semantic_origin": str(row.get("semantic_origin") or "Unknown"),
            "origin": str(row.get("origin") or "Unknown"),
            "source_id": None if row.get("source_id") is None else str(row["source_id"]),
            "parent_id": None if row.get("parent_id") is None else str(row["parent_id"]),
            "auxiliary": bool(row.get("auxiliary", False)),
            "content_type": str(row.get("content_type") or "Unknown"),
            "interaction_type": str(row.get("interaction_type") or "Unknown"),
            "quality_status": str(metadata.get("quality_status") or "Unknown"),
            "training_eligible": metadata.get("training_eligible"),
            "category": str(category or "Unknown"),
            "subcategory": str(metadata.get("subcategory") or "Unknown"),
            "scenario": str(metadata.get("scenario") or "Unknown"),
            "metadata_json": json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            "record_metadata_json": json.dumps(
                {key: value for key, value in row.items() if key not in ("messages", "embedding")},
                ensure_ascii=False, sort_keys=True,
            ),
            "messages_metadata_json": json.dumps([
                {key: value for key, value in message.items()
                 if key not in ("message_id", "person", "message_text", "message_embedding")}
                for message in messages
            ], ensure_ascii=False, sort_keys=True),
        }
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Registro {sample_id}: {exc}") from exc


def convert_split(source: Path, target: Path, *, expected_count: int, batch_size: int = 64) -> dict:
    if target.exists() or target.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"Saída existente; preserve ou use outro namespace: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
    ids: set[str] = set()
    counters: dict[str, Counter] = {key: Counter() for key in (
        "label", "dataset_origin", "semantic_origin", "origin", "quality_status", "category"
    )}
    writer = None
    batch: list[dict] = []
    total_messages = 0
    try:
        for raw in stream_json_array(source):
            row = _record(raw)
            if row["id"] in ids:
                raise ValueError(f"Registro {row['id']}: ID duplicado")
            ids.add(row["id"])
            total_messages += row["n_messages"]
            for key, counts in counters.items():
                counts[str(row[key])] += 1
            batch.append(row)
            if len(batch) >= batch_size:
                if writer is None:
                    writer = pq.ParquetWriter(temporary, SCHEMA, compression="zstd")
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            if writer is None:
                writer = pq.ParquetWriter(temporary, SCHEMA, compression="zstd")
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
        if writer is not None:
            writer.close()
            writer = None
        if len(ids) != expected_count:
            raise ValueError(f"{source}: {len(ids)} registros; esperado {expected_count}")
        digest = hashlib.sha256()
        with temporary.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        manifest = {
            "source": str(source.resolve()), "source_sha256": stream_json_array.last_sha256,
            "parquet_sha256": digest.hexdigest(), "records": len(ids),
            "messages": total_messages, "dimension": DIMENSION,
            "counts": {key: dict(counts) for key, counts in counters.items()},
        }
        temporary.replace(target)
        target.with_suffix(".manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source_root: Path, run_root: Path, *, expected_counts: dict[str, int] | None = None) -> dict:
    expected_counts = DEFAULT_COUNTS if expected_counts is None else expected_counts
    manifests = {}
    for split in ("train", "validation"):
        source = source_root / f"{split}.json"
        if not source.is_file():
            raise FileNotFoundError(source)
        folder = "dataset_train" if split == "train" else "dataset_validation"
        target = run_root / "datasets" / folder / "processed" / "messages_transformer" / "bge_chunks.parquet"
        part_manifest = target.with_suffix(".manifest.json")
        if target.exists() or part_manifest.exists():
            if not target.is_file() or not part_manifest.is_file():
                raise FileExistsError(f"Saída parcial; inspecione antes de retomar: {target}")
            previous = json.loads(part_manifest.read_text(encoding="utf-8"))
            if (previous.get("records") != expected_counts[split]
                    or previous.get("dimension") != DIMENSION
                    or previous.get("source_sha256") != _sha256(source)
                    or previous.get("parquet_sha256") != _sha256(target)):
                raise ValueError(f"Hashes ou contagens divergentes na saída existente: {target}")
            manifests[split] = previous
        else:
            manifests[split] = convert_split(source, target, expected_count=expected_counts[split])
    destination = run_root / "dataset_manifest.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing != manifests:
            raise ValueError(f"Manifesto global diverge dos splits: {destination}")
        return manifests
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--expected-train-count", type=int, default=DEFAULT_COUNTS["train"])
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_root, args.run_root,
                             expected_counts={"train": args.expected_train_count,
                                              "validation": DEFAULT_COUNTS["validation"]}),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
