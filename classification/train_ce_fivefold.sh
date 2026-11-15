#!/usr/bin/env bash
# Sequential CE training: 3 models x 5 folds = 15 runs.
# Activate your training environment first, then: bash train_ce_fivefold.sh
# Preview commands: DRY_RUN=1 bash train_ce_fivefold.sh
# Override settings: LR=3e-4 EPOCHS=50 bash train_ce_fivefold.sh
# Additional train_ce.py options can be supplied, e.g. --no_pretrained.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_ce.py"
PACK_SCRIPT="${SCRIPT_DIR}/build_packed_dataset.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${DATASET_ROOT:-${SCRIPT_DIR}/dataset_codh}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/ce_fivefold}"

EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-16}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
IMAGE_SIZE="${IMAGE_SIZE:-64}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-0}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.01}"
EARLY_STOP_MIN_EPOCHS="${EARLY_STOP_MIN_EPOCHS:-50}"
DATA_BACKEND="${DATA_BACKEND:-packed}"
pack_variant=""
for argument in "$@"; do
  if [[ "${argument}" == "--stretch" ]]; then
    pack_variant="_stretch"
  fi
done
PACKED_ROOT="${PACKED_ROOT:-${DATASET_ROOT}/packed_${IMAGE_SIZE}${pack_variant}}"
# Use this host's large RAM filesystem; /tmp may have insufficient disk space.
CACHE_DIR="${CACHE_DIR:-/dev/shm/ku2_ocr_cache}"
PACK_WORKERS="${PACK_WORKERS:-16}"

MODELS=(mobilenet_v3_large efficientnet_b0 resnet18)
FOLDS=(0 1 2 3 4)

if [[ "${DRY_RUN}" != "0" && "${DRY_RUN}" != "1" ]]; then
  echo "DRY_RUN must be 0 or 1." >&2
  exit 1
fi
if [[ "${DATA_BACKEND}" != "packed" && "${DATA_BACKEND}" != "images" ]]; then
  echo "DATA_BACKEND must be packed or images." >&2
  exit 1
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

# These arguments belong to the loop; overriding them would change the 15 runs.
for argument in "$@"; do
  case "${argument}" in
    --model|--model=*|--fold|--fold=*|--dataset_root|--dataset_root=*|--output_dir|--output_dir=*)
      echo "Do not override ${argument}; use DATASET_ROOT/OUTPUT_DIR environment variables for paths." >&2
      exit 1
      ;;
  esac
done

required_files=("${TRAIN_SCRIPT}" "${DATASET_ROOT}/classes.json" "${DATASET_ROOT}/book_splits.json")
if [[ "${DATA_BACKEND}" == "packed" ]]; then
  required_files+=("${PACK_SCRIPT}" "${DATASET_ROOT}/metadata.csv")
fi
for fold in "${FOLDS[@]}"; do
  required_files+=("${DATASET_ROOT}/splits/fold${fold}_train.csv" "${DATASET_ROOT}/splits/fold${fold}_valid.csv")
done
for file in "${required_files[@]}"; do
  if [[ ! -f "${file}" ]]; then
    echo "Required file not found: ${file}" >&2
    exit 1
  fi
done

# Check all destinations before starting a long batch. train_ce.py cannot resume.
if [[ "${DRY_RUN}" == "0" ]]; then
  for model in "${MODELS[@]}"; do
    for fold in "${FOLDS[@]}"; do
      run_dir="${OUTPUT_DIR}/${model}_fold${fold}_ce"
      if [[ -f "${run_dir}/log.csv" ]]; then
        echo "Run already exists: ${run_dir}. Choose a new OUTPUT_DIR." >&2
        exit 1
      fi
    done
  done
  mkdir -p -- "${OUTPUT_DIR}/logs"
fi

# Build once before the fifteen jobs. Completed shards are resumable and reusable.
if [[ "${DATA_BACKEND}" == "packed" ]]; then
  pack_command=("${PYTHON_BIN}" -u "${PACK_SCRIPT}" --dataset_root "${DATASET_ROOT}"
                --output_dir "${PACKED_ROOT}" --image_size "${IMAGE_SIZE}" --workers "${PACK_WORKERS}")
  for argument in "$@"; do
    if [[ "${argument}" == "--stretch" ]]; then
      pack_command+=(--stretch)
    fi
  done
  echo "Prepare packed RGB dataset:"
  printf '%q ' "${pack_command[@]}"
  printf '\n'
  if [[ "${DRY_RUN}" == "0" ]]; then
    "${pack_command[@]}"
  fi
fi

total_runs=$((${#MODELS[@]} * ${#FOLDS[@]}))
run_number=0
for model in "${MODELS[@]}"; do
  for fold in "${FOLDS[@]}"; do
    run_number=$((run_number + 1))
    run_name="${model}_fold${fold}_ce"
    console_log="${OUTPUT_DIR}/logs/${run_name}.log"
    command=(
      "${PYTHON_BIN}" -u "${TRAIN_SCRIPT}"
      --dataset_root "${DATASET_ROOT}"
      --model "${model}" --fold "${fold}"
      --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}"
      --num_workers "${NUM_WORKERS}" --image_size "${IMAGE_SIZE}"
      --lr "${LR}" --weight_decay "${WEIGHT_DECAY}"
      --seed "${SEED}" --device "${DEVICE}"
      --early_stop_patience "${EARLY_STOP_PATIENCE}"
      --early_stop_min_delta "${EARLY_STOP_MIN_DELTA}"
      --early_stop_min_epochs "${EARLY_STOP_MIN_EPOCHS}"
      --data_backend "${DATA_BACKEND}" --packed_root "${PACKED_ROOT}" --cache_dir "${CACHE_DIR}"
      --output_dir "${OUTPUT_DIR}"
      "$@"
    )
    echo "[${run_number}/${total_runs}] ${run_name}"
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" == "0" ]]; then
      if "${command[@]}" 2>&1 | tee -a -- "${console_log}"; then
        echo "Completed: ${run_name}"
      else
        exit_code=$?
        echo "Failed: ${run_name} (exit ${exit_code}). Log: ${console_log}" >&2
        exit "${exit_code}"
      fi
    fi
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Prepared ${total_runs} commands; no training started."
else
  echo "All ${total_runs} training runs completed. Outputs: ${OUTPUT_DIR}"
fi
