#!/usr/bin/env bash
set -euo pipefail

results_root="results/ehunam/runs/lr_scheduler_screen"
mkdir -p "$results_root"
exec > >(tee -a "$results_root/ad_queue.log") 2>&1

for settings in \
  configs/ehunam/screen_mlp_lstm_summary_plateau_moderate_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_summary_cosine_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_summary_plateau_moderate_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_summary_cosine_seed1_fold_d_settings.json
do
  PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run overfit \
    --settings "$settings"
done
