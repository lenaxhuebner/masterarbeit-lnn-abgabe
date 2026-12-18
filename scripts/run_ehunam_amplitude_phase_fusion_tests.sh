#!/usr/bin/env bash
set -euo pipefail

fusion_results="results/ehunam/runs/screen_amplitude_phase_logit_fusion_seed1_fold_f"
mkdir -p "${fusion_results}"

echo "[$(date --iso-8601=seconds)] Selecting checkpoint-fusion weight on validation data" \
    | tee -a "${fusion_results}/training.log"
PYTHONUNBUFFERED=1 .venv/bin/python \
    -m src.analysis.evaluate_ehunam_logit_fusion \
    --manifest data/manifests/ehunam/loso/fold_test_f.csv \
    --amplitude-checkpoint \
        results/ehunam/runs/longrun_6d/lstm_bucketed_seeds123/fold_test_f/lstm_seed1_20260918_044434_best_model.pt \
    --phase-checkpoint \
        results/ehunam/runs/screen_mlp_lstm_phase_lrt_seed1_fold_f/fold_test_f/lstm_seed1_20260924_160807_best_model.pt \
    --output "${fusion_results}/fusion_summary.json" \
    2>&1 | tee -a "${fusion_results}/training.log"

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
    "screen_dual_mlp_asymmetric_phase8_seed1_fold_f" \
    "configs/ehunam/screen_dual_mlp_asymmetric_phase8_seed1_fold_f_settings.json"

run_loso \
    "screen_dual_mlp_asymmetric_phase16_seed1_fold_f" \
    "configs/ehunam/screen_dual_mlp_asymmetric_phase16_seed1_fold_f_settings.json"

run_loso \
    "screen_dual_mlp_residual_phase16_seed1_fold_f" \
    "configs/ehunam/screen_dual_mlp_residual_phase16_seed1_fold_f_settings.json"
