#!/usr/bin/env bash
set -euo pipefail

run_loso() {
    local name="$1"
    local settings="$2"
    local results="results/ehunam/runs/${name}"
    mkdir -p "${results}"
    echo "[$(date --iso-8601=seconds)] Starting ${name}" \
        | tee -a "${results}/training.log"
    PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
        --settings "${settings}" \
        --results-dir "${results}" \
        --test-subject f 2>&1 | tee -a "${results}/training.log"
    echo "[$(date --iso-8601=seconds)] Finished ${name}" \
        | tee -a "${results}/training.log"
}

run_loso \
    "screen_dual_mlp_asymmetric_phase16_seed1_fold_f" \
    "configs/ehunam/screen_dual_mlp_asymmetric_phase16_seed1_fold_f_settings.json"

run_loso \
    "screen_dual_mlp_residual_phase16_seed1_fold_f" \
    "configs/ehunam/screen_dual_mlp_residual_phase16_seed1_fold_f_settings.json"
