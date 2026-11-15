#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNS_DIR="${RUNS_DIR:-${SCRIPT_DIR}/runs/detect}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/runs/benchmark}"
DATASET_ROOT="${DATASET_ROOT:-${SCRIPT_DIR}/dataset_codh}"
FOLDS_DIR="${FOLDS_DIR:-${DATASET_ROOT}/folds}"
read -r -a folds <<< "${FOLDS:-0 1 2 3 4}"
models=(yolov8l yolov9c yolov10l yolo11l yolov12l)

# Validate all selected checkpoints before starting any expensive measurement.
for fold in "${folds[@]}"; do
  if [[ ! "${fold}" =~ ^[0-4]$ ]]; then
    echo "Invalid fold: ${fold}; expected 0 through 4" >&2
    exit 1
  fi
  for model in "${models[@]}"; do
    checkpoint="${RUNS_DIR}/${model}_fold${fold}/weights/best.pt"
    if [[ ! -f "${checkpoint}" ]]; then
      echo "Checkpoint not found: ${checkpoint}" >&2
      exit 1
    fi
  done
done

for fold in "${folds[@]}"; do
  entries=()
  for model in "${models[@]}"; do
    entries+=("${model}=${RUNS_DIR}/${model}_fold${fold}/weights/best.pt")
  done
  # Within each fold, every architecture uses exactly the same validation images.
  "${PYTHON_BIN}" "${SCRIPT_DIR}/latency.py" \
    --data "${FOLDS_DIR}/fold${fold}/data.yaml" \
    --models "${entries[@]}" \
    --output "${OUTPUT_DIR}/fold${fold}" \
    "$@"
done
