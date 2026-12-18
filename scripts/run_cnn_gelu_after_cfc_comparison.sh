#!/usr/bin/env bash
set -euo pipefail

comparison_log="results/ehunam/runs/compare_cfc_bucketing/comparison.log"
results_path="results/ehunam/runs/screen_cnn_gelu_seed1"
log_path="${results_path}/training.log"
mkdir -p "${results_path}"

echo "[$(date --iso-8601=seconds)] Waiting for CfC comparison" | tee -a "${log_path}"
until grep -q "Finished length-bucketed batches" "${comparison_log}"; do
    sleep 30
done

echo "[$(date --iso-8601=seconds)] Starting CNN GELU screening" | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/screen_cnn_gelu_seed1_settings.json \
    --results-dir "${results_path}" \
    --test-subject a \
    --test-subject d \
    --test-subject f 2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished CNN GELU screening" | tee -a "${log_path}"
