#!/usr/bin/env bash
set -euo pipefail

results_root="results/ehunam/runs/bidirectional_lstm_screen"
mkdir -p "$results_root"
exec > >(tee -a "$results_root/queue.log") 2>&1

for settings in \
  configs/ehunam/screen_mlp_bilstm_hidden23_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_bilstm_hidden39_seed1_fold_f_settings.json
do
  PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run overfit \
    --settings "$settings"
done
