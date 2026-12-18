#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

log_dir="results/nfs_fi/runs/weekend_confirmation"
mkdir -p "${log_dir}"
master_log="${log_dir}/queue.log"

run_experiment() {
    local label="$1"
    local settings="$2"
    local run_log="${log_dir}/${label}.log"

    echo "[$(date --iso-8601=seconds)] Starting ${label}" | tee -a "${master_log}"
    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
        -m src.experiments.nfs_fi.run "${settings}" --no-test \
        2>&1 | tee "${run_log}"
    echo "[$(date --iso-8601=seconds)] Finished ${label}" | tee -a "${master_log}"
}

echo "[$(date --iso-8601=seconds)] Weekend confirmation queue started" \
    | tee -a "${master_log}"

run_experiment \
    "cfc_seeds23_100epochs" \
    "configs/nfs_fi/confirm_mlp_cfc_group36_37_100epochs_seeds23_settings.json"

run_experiment \
    "lstm_seeds123_100epochs" \
    "configs/nfs_fi/confirm_mlp_lstm_group36_37_100epochs_seeds123_settings.json"

echo "[$(date --iso-8601=seconds)] Weekend confirmation queue completed" \
    | tee -a "${master_log}"
