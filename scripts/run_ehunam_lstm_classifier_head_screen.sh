#!/usr/bin/env bash
set -euo pipefail

results_root="results/ehunam/runs/lstm_classifier_head_screen"
mkdir -p "$results_root"
exec > >(tee -a "$results_root/queue.log") 2>&1

for settings in \
  configs/ehunam/screen_mlp_lstm_head32_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head32_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head32_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_lstm_head32_dropout01_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head32_dropout01_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head32_dropout01_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_dropout01_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_dropout01_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head64_dropout01_seed1_fold_f_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_dropout01_seed1_fold_a_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_dropout01_seed1_fold_d_settings.json \
  configs/ehunam/screen_mlp_lstm_head128_dropout01_seed1_fold_f_settings.json
do
  results_dir="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["results_dir"])' "$settings")"
  if find "$results_dir" -maxdepth 1 -type f -name '*_seeds_*_summary.json' -print -quit 2>/dev/null | grep -q .; then
    echo "SKIP completed: $settings"
    continue
  fi

  PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run overfit \
    --settings "$settings"
done

PYTHONPATH=. .venv/bin/python -u \
  -m src.analysis.evaluate_ehunam_validation_errors \
  --results-root "$results_root"
