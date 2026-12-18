#!/usr/bin/env bash
set -euo pipefail

results_path="results/ehunam/runs/final_mlp_lstm_lr001_remaining_loso"
log_path="${results_path}/training.log"
mkdir -p "${results_path}"

echo "[$(date --iso-8601=seconds)] Starting final MLP-LSTM LOSO folds B, C, E, G" \
    | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/final_mlp_lstm_lr001_remaining_loso_settings.json \
    --results-dir "${results_path}" \
    --test-subject b \
    --test-subject c \
    --test-subject e \
    --test-subject g \
    2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished final MLP-LSTM LOSO folds B, C, E, G" \
    | tee -a "${log_path}"
