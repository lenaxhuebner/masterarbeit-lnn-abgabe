#!/usr/bin/env bash
set -euo pipefail

settings="configs/ehunam/final_mlp_cfc_fixed_lr_loso_seeds123_settings.json"
results="results/ehunam/runs/final_mlp_cfc_fixed_lr_loso_seeds123"
log="${results}/training.log"

mkdir -p "${results}"

.venv/bin/python -u -m src.experiments.ehunam.run loso \
    --settings "${settings}" \
    --results-dir "${results}" \
    2>&1 | tee "${log}"
