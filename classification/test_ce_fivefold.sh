#!/usr/bin/env bash
# Sequential OOD testing: 3 models x 5 folds = 15 checkpoints.
# Activate the training environment, then: bash test_ce_fivefold.sh
# Preview commands: DRY_RUN=1 bash test_ce_fivefold.sh
# Smoke test: DEVICE=cpu NUM_WORKERS=0 bash test_ce_fivefold.sh --max_batches 2
# Override settings with PYTHON_BIN, DATASET_ROOT, CHECKPOINT_ROOT, OUTPUT_DIR,
# BATCH_SIZE, NUM_WORKERS, CPU_THREADS and DEVICE. Extra test_ce.py options
# such as --amp, --no_progress and --verify_images are forwarded.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TEST_SCRIPT="${SCRIPT_DIR}/test_ce.py"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${DATASET_ROOT:-${SCRIPT_DIR}/dataset_ood}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${SCRIPT_DIR}/outputs/ce_fivefold}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/ood_test}"
BATCH_SIZE="${BATCH_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-16}"
CPU_THREADS="${CPU_THREADS:-8}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"

MODELS=(mobilenet_v3_large efficientnet_b0 resnet18)
FOLDS=(0 1 2 3 4)
RUN_KIND="full"

if [[ "${DRY_RUN}" != "0" && "${DRY_RUN}" != "1" ]]; then
  echo "DRY_RUN must be 0 or 1." >&2
  exit 1
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

# Keep model/fold selection fixed; smoke outputs must not replace full results.
for argument in "$@"; do
  case "${argument}" in
    --model|--model=*|--folds|--folds=*|--checkpoint|--checkpoint=*|--checkpoint_root|--checkpoint_root=*|--dataset_root|--dataset_root=*|--output_dir|--output_dir=*)
      echo "Do not override ${argument}; this script tests all 15 checkpoints. Use DATASET_ROOT/CHECKPOINT_ROOT/OUTPUT_DIR for paths." >&2
      exit 1
      ;;
    --max_batches|--max_batches=*)
      RUN_KIND="smoke"
      ;;
  esac
done

# Check every checkpoint before beginning a potentially long test run.
required_files=("${TEST_SCRIPT}" "${SCRIPT_DIR}/train_ce.py"
                "${SCRIPT_DIR}/packed_dataset.py" "${SCRIPT_DIR}/prepare_ood_dataset.py"
                "${DATASET_ROOT}/labels.csv")
for model in "${MODELS[@]}"; do
  for fold in "${FOLDS[@]}"; do
    required_files+=("${CHECKPOINT_ROOT}/${model}_fold${fold}_ce/best.pth")
  done
done
for file in "${required_files[@]}"; do
  if [[ ! -f "${file}" ]]; then
    echo "Required file not found: ${file}" >&2
    exit 1
  fi
done

if [[ "${DRY_RUN}" == "0" ]]; then
  mkdir -p -- "${OUTPUT_DIR}/logs/${RUN_KIND}"
fi

model_number=0
for model in "${MODELS[@]}"; do
  model_number=$((model_number + 1))
  model_output="${OUTPUT_DIR}/${model}/${RUN_KIND}"
  console_log="${OUTPUT_DIR}/logs/${RUN_KIND}/${model}_fivefold.log"
  # test_ce.py runs folds sequentially and saves the five-fold mean/std itself.
  command=(
    "${PYTHON_BIN}" -u "${TEST_SCRIPT}"
    --dataset_root "${DATASET_ROOT}"
    --checkpoint_root "${CHECKPOINT_ROOT}"
    --model "${model}" --folds "${FOLDS[@]}"
    --batch_size "${BATCH_SIZE}" --num_workers "${NUM_WORKERS}"
    --cpu_threads "${CPU_THREADS}" --device "${DEVICE}"
    --output_dir "${model_output}"
    "$@"
  )
  echo "[${model_number}/${#MODELS[@]}] ${model}: folds ${FOLDS[*]}"
  printf '%q ' "${command[@]}"
  printf '\n'
  if [[ "${DRY_RUN}" == "0" ]]; then
    if "${command[@]}" 2>&1 | tee -a -- "${console_log}"; then
      echo "Completed: ${model}. Results: ${model_output}"
    else
      exit_code=$?
      echo "Failed: ${model} (exit ${exit_code}). Log: ${console_log}" >&2
      exit "${exit_code}"
    fi
  fi
done

total_checkpoints=$((${#MODELS[@]} * ${#FOLDS[@]}))
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Prepared ${#MODELS[@]} commands for ${total_checkpoints} checkpoints; no testing started."
else
  echo "All ${total_checkpoints} checkpoint tests completed. Outputs: ${OUTPUT_DIR}"
fi
