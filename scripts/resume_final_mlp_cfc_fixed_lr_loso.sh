#!/usr/bin/env bash
set -euo pipefail

results="results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123"
resume_dir="${results}/resume_missing"
log="${resume_dir}/resume.log"
mkdir -p "${resume_dir}"

exec > >(tee -a "${log}") 2>&1

echo "[$(date --iso-8601=seconds)] Restarting missing CfC runs: F seeds 2/3"
.venv/bin/python -u -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/final_mlp_cfc_fixed_lr_loso_f_seeds23_settings.json \
    --results-dir "${results}" \
    --test-subject f

echo "[$(date --iso-8601=seconds)] Starting missing CfC runs: G seeds 1/2/3"
.venv/bin/python -u -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/final_mlp_cfc_fixed_lr_loso_g_seeds123_settings.json \
    --results-dir "${results}" \
    --test-subject g

echo "[$(date --iso-8601=seconds)] Aggregating all completed CfC folds"
.venv/bin/python -u -m scripts.aggregate_existing_ehunam_loso \
    --results-dir "${results}" \
    --model cfc

echo "[$(date --iso-8601=seconds)] CfC LOSO resume queue completed"
