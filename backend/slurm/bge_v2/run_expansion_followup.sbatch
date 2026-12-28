#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=a169194@dac.unicamp.br
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
cd "${HORUS_PROJECT_ROOT:?}"
root="${HORUS_BGE_V2_ROOT:?}"
smoke_job="${HORUS_SMOKE_JOB:?}"
state="$(sacct -X -j "$smoke_job" -n -o State --parsable2 | head -1 | tr -d ' ')"
if [[ "$state" != COMPLETED ]]; then
  echo "Smoke $smoke_job não terminou com sucesso: $state" >&2
  exit 1
fi
python3 - "$root" "${HORUS_WINNER_SUMMARY:?}" <<'PY'
import hashlib, json, sys
from pathlib import Path

root, winner = map(Path, sys.argv[1:])
smoke = root / "results/expansion_study/smoke"
marker = json.loads((smoke / "complete.json").read_text(encoding="utf-8"))
dataset = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
if (marker.get("status") != "passed" or marker.get("external_predictions") != 16
        or dataset["train"]["records"] != 51913
        or dataset["validation"]["records"] != 5257):
    raise ValueError("Smoke ou cobertura do dataset incompletos")
files = {
    "train": root / "results/expansion_study/cache/chronological_window_4/train/shard-000.parquet",
    "validation": root / "results/expansion_study/cache/chronological_window_4/validation/shard-000.parquet",
    "winner": winner,
}
model = smoke / "models/chronological_window_4/seed-42"
files.update(model=model / "model.pth",
             predictions=model / "predictions_validation.parquet")
for key, path in files.items():
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    expected = marker["inputs_sha256"][key] if key in marker["inputs_sha256"] else marker[f"{key}_sha256"]
    if digest != expected:
        raise ValueError(f"Checksum divergente no smoke: {path}")
print("Smoke e preparação verificados; liberando pipeline completa")
PY
bash backend/slurm/bge_v2/submit_expansion_study.sh --submit --reuse-prepared --after="$smoke_job"
