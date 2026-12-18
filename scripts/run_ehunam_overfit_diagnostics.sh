#!/usr/bin/env bash
set -euo pipefail

run_overfit() {
    local name="$1"
    local settings="$2"
    local results="results/ehunam/runs/${name}"
    mkdir -p "${results}"
    echo "[$(date --iso-8601=seconds)] Starting ${name}" \
        | tee -a "${results}/training.log"
    PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run overfit \
        --settings "${settings}" 2>&1 | tee -a "${results}/training.log"
    echo "[$(date --iso-8601=seconds)] Finished ${name}" \
        | tee -a "${results}/training.log"
}

run_overfit \
    "overfit_mlp_lstm_last_seed1_fold_f" \
    "configs/ehunam/overfit_mlp_lstm_last_seed1_fold_f_settings.json"
