#!/usr/bin/env bash
# Builds the project, runs the full experiment suite, and writes every
# proof-of-execution artifact (logs, CSVs, charts, images) to results/.
#
# Usage:  ./run.sh [INPUT_DIR]          (default: data/input)
# Env:    SIGMA=2.0 REPEAT=5 SKIP_BUILD=1
#
# Prepare input images first, e.g.:
#   python3 scripts/prepare_data.py --source sipi --sets misc aerials
set -euo pipefail
cd "$(dirname "$0")"

INPUT_DIR="${1:-data/input}"
OUTPUT_DIR="data/output"
RESULTS_DIR="results"
BIN="${BIN:-./bin/image_pipeline.exe}"
SIGMA="${SIGMA:-2.0}"
REPEAT="${REPEAT:-5}"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  make
fi
if ! compgen -G "${INPUT_DIR}/*.p[pg]m" > /dev/null; then
  echo "No .ppm/.pgm images in ${INPUT_DIR}."
  echo "Run: python3 scripts/prepare_data.py --source sipi --sets misc aerials"
  exit 1
fi

mkdir -p "${RESULTS_DIR}/logs" "${OUTPUT_DIR}"
rm -f "${RESULTS_DIR}"/*.csv "${OUTPUT_DIR}"/*.pgm
LOG="${RESULTS_DIR}/logs/run_$(date +%Y%m%d_%H%M%S).log"

# Echo a command, run it, and keep going if it fails (the log shows why).
run() {
  echo
  echo "\$ $*"
  "$@" || echo "!! command exited with status $?"
}

{
  echo "# Run started: $(date)"
  echo "# Host: $(uname -srm)"
  nvidia-smi || echo "(nvidia-smi not available)"
  nvcc --version 2> /dev/null | tail -n 2 || true

  echo
  echo "################ 1. Main run: full batch, verified against CPU ####"
  run "${BIN}" --input "${INPUT_DIR}" --output "${OUTPUT_DIR}" \
      --streams 4 --sigma "${SIGMA}" --repeat "${REPEAT}" \
      --save-stages --cpu-check --profile \
      --per-image-csv "${RESULTS_DIR}/per_image.csv" \
      --stage-csv "${RESULTS_DIR}/stage_profile_tiled.csv" \
      --benchmark-csv "${RESULTS_DIR}/benchmark.csv"

  echo
  echo "################ 2. Stream sweep: copy/compute overlap ###########"
  for streams in 1 2 4 8 16; do
    run "${BIN}" --input "${INPUT_DIR}" --no-save --streams "${streams}" \
        --sigma "${SIGMA}" --repeat "${REPEAT}" \
        --benchmark-csv "${RESULTS_DIR}/streams_sweep.csv"
  done

  echo
  echo "################ 3. Naive vs shared-memory kernels ###############"
  run "${BIN}" --input "${INPUT_DIR}" --no-save --naive --streams 4 \
      --sigma "${SIGMA}" --repeat "${REPEAT}" --cpu-check --profile \
      --stage-csv "${RESULTS_DIR}/stage_profile_naive.csv" \
      --benchmark-csv "${RESULTS_DIR}/kernel_compare.csv"
  run "${BIN}" --input "${INPUT_DIR}" --no-save --streams 4 \
      --sigma "${SIGMA}" --repeat "${REPEAT}" \
      --benchmark-csv "${RESULTS_DIR}/kernel_compare.csv"

  echo
  echo "################ 4. Blur radius sweep (tiled vs naive) ###########"
  for sigma in 1.0 2.0 3.0 4.0 5.0; do
    for kind in tiled naive; do
      extra=()
      [[ "${kind}" == "naive" ]] && extra=(--naive)
      run "${BIN}" --input "${INPUT_DIR}" --no-save --streams 4 \
          --sigma "${sigma}" --repeat "${REPEAT}" "${extra[@]}" \
          --benchmark-csv "${RESULTS_DIR}/sigma_sweep.csv"
    done
  done

  echo
  echo "# Run finished: $(date)"
} 2>&1 | tee "${LOG}"

python3 scripts/make_report.py --input "${INPUT_DIR}" \
    --output "${OUTPUT_DIR}" --results "${RESULTS_DIR}" \
  || echo "Report generation failed (needs numpy, Pillow, matplotlib)."

echo
echo "Done. Log: ${LOG}"
echo "Summary: ${RESULTS_DIR}/RESULTS.md"
