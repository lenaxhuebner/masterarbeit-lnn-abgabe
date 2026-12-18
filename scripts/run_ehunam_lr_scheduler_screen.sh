#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run overfit \
  --settings configs/ehunam/screen_mlp_lstm_summary_plateau_moderate_seed1_fold_f_settings.json

PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run overfit \
  --settings configs/ehunam/screen_mlp_lstm_summary_cosine_seed1_fold_f_settings.json
