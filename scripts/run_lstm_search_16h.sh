#!/usr/bin/env bash
set -euo pipefail

results_path="results/ehunam/runs/lstm_search_16h"
log_path="${results_path}/training.log"
mkdir -p "${results_path}"

echo "[$(date --iso-8601=seconds)] Starting staged LSTM search" | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.lstm_search \
    --settings configs/ehunam/lstm_search_16h_settings.json \
    2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished staged LSTM search" | tee -a "${log_path}"
