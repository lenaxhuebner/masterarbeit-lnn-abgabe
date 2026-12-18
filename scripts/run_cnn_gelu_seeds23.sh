#!/usr/bin/env bash
set -euo pipefail

results_path="results/ehunam/runs/screen_cnn_gelu_seeds23"
log_path="${results_path}/training.log"
mkdir -p "${results_path}"

echo "[$(date --iso-8601=seconds)] Starting CNN GELU seeds 2 and 3" | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/screen_cnn_gelu_seeds23_settings.json \
    --results-dir "${results_path}" \
    --test-subject a \
    --test-subject d \
    --test-subject f 2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished CNN GELU seeds 2 and 3" | tee -a "${log_path}"
