#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUNS_DIR="${RUNS_DIR:-${SCRIPT_DIR}/runs/detect}"
FOLDS_DIR="${FOLDS_DIR:-${SCRIPT_DIR}/dataset_codh/folds}"
VALID_SCRIPT="${SCRIPT_DIR}/valid.py"
MODELS=(yolov8l yolov9c yolov10l yolo11l yolov12l)

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

# CUDA 13 wheels install NVRTC in site-packages/nvidia/cu13/lib.
# Make its builtins visible to the loader before PyTorch starts.
nvrtc_library_path="$("${PYTHON_BIN}" - <<'PY'
from importlib.metadata import PackageNotFoundError, distribution

try:
    package = distribution("nvidia-cuda-nvrtc")
except PackageNotFoundError:
    pass
else:
    directories = {
        str(package.locate_file(file).parent.resolve())
        for file in package.files or ()
        if file.name.startswith("libnvrtc-builtins.so.")
        and package.locate_file(file).is_file()
    }
    print(":".join(sorted(directories)))
PY
)"
if [[ -n "${nvrtc_library_path}" ]]; then
  export LD_LIBRARY_PATH="${nvrtc_library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  echo "NVRTC library path: ${nvrtc_library_path}"
fi

# Check all inputs before starting the 25 validation runs.
required_files=("${VALID_SCRIPT}")
for fold in {0..4}; do
  required_files+=("${FOLDS_DIR}/fold${fold}/data.yaml")
  for model in "${MODELS[@]}"; do
    required_files+=("${RUNS_DIR}/${model}_fold${fold}/weights/best.pt")
  done
done
for file in "${required_files[@]}"; do
  if [[ ! -f "${file}" ]]; then
    echo "Required file not found: ${file}" >&2
    exit 1
  fi
done

total_runs=$((${#MODELS[@]} * 5))
run_number=0
for model in "${MODELS[@]}"; do
  for fold in {0..4}; do
    run_number=$((run_number + 1))
    run_name="${model}_fold${fold}_val"
    echo "[${run_number}/${total_runs}] Validating ${model} on fold${fold}"
    command=(
      "${PYTHON_BIN}" "${VALID_SCRIPT}"
      --model "${RUNS_DIR}/${model}_fold${fold}/weights/best.pt"
      --data "${FOLDS_DIR}/fold${fold}/data.yaml"
      --split val
      --project "${RUNS_DIR}"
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

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run complete: ${total_runs} validation commands prepared."
else
  echo "All ${total_runs} validation runs completed."
fi
