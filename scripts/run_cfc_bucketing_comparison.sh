#!/usr/bin/env bash
set -euo pipefail

comparison_root="results/ehunam/runs/compare_cfc_bucketing"
log_path="${comparison_root}/comparison.log"
mkdir -p "${comparison_root}"

run_variant() {
    local settings_path="$1"
    local results_path="$2"
    local label="$3"
    echo "[$(date --iso-8601=seconds)] Starting ${label}" | tee -a "${log_path}"
    PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
        --settings "${settings_path}" \
        --results-dir "${results_path}" \
        --test-subject f 2>&1 | tee -a "${log_path}"
    echo "[$(date --iso-8601=seconds)] Finished ${label}" | tee -a "${log_path}"
}

run_variant \
    "configs/ehunam/compare_cfc_random_batches_settings.json" \
    "${comparison_root}/random_batches" \
    "ordinary random batches"

run_variant \
    "configs/ehunam/compare_cfc_length_buckets_settings.json" \
    "${comparison_root}/length_bucketed" \
    "length-bucketed batches"
