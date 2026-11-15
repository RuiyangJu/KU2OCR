#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train.py"
FOLDS_DIR="${FOLDS_DIR:-${SCRIPT_DIR}/dataset_codh/folds}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODELS=(
  "${SCRIPT_DIR}/ultralytics/cfg/models/v8/yolov8l.yaml"
  "${SCRIPT_DIR}/ultralytics/cfg/models/v9/yolov9c.yaml"
  "${SCRIPT_DIR}/ultralytics/cfg/models/v10/yolov10l.yaml"
  "${SCRIPT_DIR}/ultralytics/cfg/models/11/yolo11l.yaml"
  "${SCRIPT_DIR}/ultralytics/cfg/models/v12/yolov12l.yaml"
)

for required_file in "${TRAIN_SCRIPT}" "${MODELS[@]}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required file not found: ${required_file}" >&2
    exit 1
  fi
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

for fold in {0..4}; do
  data_yaml="${FOLDS_DIR}/fold${fold}/data.yaml"
  if [[ ! -f "${data_yaml}" ]]; then
    echo "Dataset YAML not found: ${data_yaml}" >&2
    exit 1
  fi
done

cd "${PROJECT_ROOT}"

total_runs=25
run_number=0
for model_yaml in "${MODELS[@]}"; do
  model_name="$(basename -- "${model_yaml}" .yaml)"
  for fold in {0..4}; do
    run_number=$((run_number + 1))
    data_yaml="${FOLDS_DIR}/fold${fold}/data.yaml"
    run_name="${model_name}_fold${fold}"

    echo "[$run_number/$total_runs] Training ${model_name} on fold${fold}"
    command=(
      "${PYTHON_BIN}"
      "${TRAIN_SCRIPT}"
      --model "${model_yaml}"
      --data "${data_yaml}"
      --name "${run_name}"
    )

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      printf '%q ' "${command[@]}"
      printf '\n'
    else
      "${command[@]}"
    fi
  done
done

echo "All ${total_runs} training runs completed."
