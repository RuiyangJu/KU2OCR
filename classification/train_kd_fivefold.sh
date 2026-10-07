#!/usr/bin/env bash
# Sequential masked KD training: EfficientNet-B0 x 5 folds = 5 runs.
# Activate DKDS first, then from classification/: bash train_kd_fivefold.sh
# Preview: DRY_RUN=1 bash train_kd_fivefold.sh
# Override: TEMPERATURE=4 KD_WEIGHT=0.5 bash train_kd_fivefold.sh
# Extra train_kd.py options are forwarded, e.g. --teacher_amp --no_progress.
# Reuse student packed_64 and build native 128x128 bicubic METOM cache once.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_kd.py"
PACK_SCRIPT="${SCRIPT_DIR}/build_packed_dataset.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${DATASET_ROOT:-${SCRIPT_DIR}/dataset}"
TEACHER_DIR="${TEACHER_DIR:-${SCRIPT_DIR}/models/Metom}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/kd_fivefold}"

EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-16}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
IMAGE_SIZE="${IMAGE_SIZE:-64}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
CPU_THREADS="${CPU_THREADS:-8}"
TEMPERATURE="${TEMPERATURE:-4}"
KD_WEIGHT="${KD_WEIGHT:-1}"
TEACHER_BATCH_SIZE="${TEACHER_BATCH_SIZE:-128}"
TEACHER_AMP="${TEACHER_AMP:-0}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
DRY_RUN="${DRY_RUN:-0}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-0}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.01}"
EARLY_STOP_MIN_EPOCHS="${EARLY_STOP_MIN_EPOCHS:-50}"
DATA_BACKEND="${DATA_BACKEND:-packed}"
PACK_WORKERS="${PACK_WORKERS:-16}"
CACHE_DIR="${CACHE_DIR:-/dev/shm/ku2_ocr_cache}"
pack_variant=""
for argument in "$@"; do
  if [[ "${argument}" == "--stretch" ]]; then
    pack_variant="_stretch"
  fi
done
PACKED_ROOT="${PACKED_ROOT:-${DATASET_ROOT}/packed_${IMAGE_SIZE}${pack_variant}}"
TEACHER_PACKED_ROOT="${TEACHER_PACKED_ROOT:-${DATASET_ROOT}/packed_128_metom}"

MODELS=(efficientnet_b0)
FOLDS=(0 1 2 3 4)

if [[ "${DRY_RUN}" != "0" && "${DRY_RUN}" != "1" ]]; then
  echo "DRY_RUN must be 0 or 1." >&2
  exit 1
fi
if [[ "${TEACHER_AMP}" != "0" && "${TEACHER_AMP}" != "1" ]]; then
  echo "TEACHER_AMP must be 0 or 1." >&2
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

# Keep all jobs and the preflight checks consistent with the loop's paths.
allow_teacher_download=0
for argument in "$@"; do
  case "${argument}" in
    --model|--model=*|--fold|--fold=*|--image_size|--image_size=*|--dataset_root|--dataset_root=*|--output_dir|--output_dir=*|--teacher_dir|--teacher_dir=*|--data_backend|--data_backend=*|--packed_root|--packed_root=*|--teacher_packed_root|--teacher_packed_root=*)
      echo "Do not override ${argument}; use environment variables for dataset/teacher/output/cache paths, IMAGE_SIZE and DATA_BACKEND." >&2
      exit 1
      ;;
    --allow_teacher_download)
      allow_teacher_download=1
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
if [[ "${allow_teacher_download}" == "0" ]]; then
  for name in config.json preprocessor_config.json configuration_metom.py modeling_metom.py model.safetensors; do
    required_files+=("${TEACHER_DIR}/${name}")
  done
fi
for file in "${required_files[@]}"; do
  if [[ ! -f "${file}" ]]; then
    echo "Required file not found: ${file}" >&2
    exit 1
  fi
done

# train_kd.py cannot resume; check every destination before starting the batch.
if [[ "${DRY_RUN}" == "0" ]]; then
  for model in "${MODELS[@]}"; do
    for fold in "${FOLDS[@]}"; do
      run_dir="${OUTPUT_DIR}/${model}_fold${fold}_kd"
      if [[ -f "${run_dir}/log.csv" ]]; then
        echo "Run already exists: ${run_dir}. Choose a new OUTPUT_DIR." >&2
        exit 1
      fi
    done
  done
  mkdir -p -- "${OUTPUT_DIR}/logs"
fi

if [[ "${DATA_BACKEND}" == "packed" ]]; then
  student_pack=("${PYTHON_BIN}" -u "${PACK_SCRIPT}" --dataset_root "${DATASET_ROOT}"
                --output_dir "${PACKED_ROOT}" --image_size "${IMAGE_SIZE}" --workers "${PACK_WORKERS}")
  if [[ "${pack_variant}" == "_stretch" ]]; then
    student_pack+=(--stretch)
  fi
  teacher_pack=("${PYTHON_BIN}" -u "${PACK_SCRIPT}" --dataset_root "${DATASET_ROOT}"
                --output_dir "${TEACHER_PACKED_ROOT}" --image_size 128 --stretch
                --resample bicubic --workers "${PACK_WORKERS}")
  for pack_role in student teacher; do
    if [[ "${pack_role}" == "student" ]]; then
      pack_command=("${student_pack[@]}")
    else
      pack_command=("${teacher_pack[@]}")
    fi
    echo "Prepare ${pack_role} packed cache (completed cache is reused):"
    printf '%q ' "${pack_command[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" == "0" ]]; then
      "${pack_command[@]}"
    fi
  done
fi

teacher_options=()
if [[ "${TEACHER_AMP}" == "1" ]]; then
  teacher_options+=(--teacher_amp)
fi

total_runs=$((${#MODELS[@]} * ${#FOLDS[@]}))
run_number=0
for model in "${MODELS[@]}"; do
  for fold in "${FOLDS[@]}"; do
    run_number=$((run_number + 1))
    run_name="${model}_fold${fold}_kd"
    console_log="${OUTPUT_DIR}/logs/${run_name}.log"
    command=(
      "${PYTHON_BIN}" -u "${TRAIN_SCRIPT}"
      --dataset_root "${DATASET_ROOT}"
      --model "${model}" --fold "${fold}"
      --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}"
      --num_workers "${NUM_WORKERS}" --image_size "${IMAGE_SIZE}"
      --lr "${LR}" --weight_decay "${WEIGHT_DECAY}"
      --seed "${SEED}" --device "${DEVICE}" --cpu_threads "${CPU_THREADS}"
      --teacher_dir "${TEACHER_DIR}"
      --teacher_batch_size "${TEACHER_BATCH_SIZE}"
      --attn_implementation "${ATTN_IMPLEMENTATION}"
      --temperature "${TEMPERATURE}" --kd_weight "${KD_WEIGHT}"
      --data_backend "${DATA_BACKEND}" --packed_root "${PACKED_ROOT}"
      --teacher_packed_root "${TEACHER_PACKED_ROOT}" --cache_dir "${CACHE_DIR}"
      --early_stop_patience "${EARLY_STOP_PATIENCE}"
      --early_stop_min_delta "${EARLY_STOP_MIN_DELTA}"
      --early_stop_min_epochs "${EARLY_STOP_MIN_EPOCHS}"
      --output_dir "${OUTPUT_DIR}"
      "${teacher_options[@]}"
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
  echo "All ${total_runs} KD training runs completed. Outputs: ${OUTPUT_DIR}"
fi
