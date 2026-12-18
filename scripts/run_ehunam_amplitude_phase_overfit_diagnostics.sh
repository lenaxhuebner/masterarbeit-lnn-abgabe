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
    "overfit_dual_mlp_asymmetric_phase8_seed1_fold_f" \
    "configs/ehunam/overfit_dual_mlp_asymmetric_phase8_seed1_fold_f_settings.json"

run_overfit \
    "overfit_dual_mlp_asymmetric_phase16_seed1_fold_f" \
    "configs/ehunam/overfit_dual_mlp_asymmetric_phase16_seed1_fold_f_settings.json"

run_overfit \
    "overfit_dual_mlp_residual_phase16_seed1_fold_f" \
    "configs/ehunam/overfit_dual_mlp_residual_phase16_seed1_fold_f_settings.json"
