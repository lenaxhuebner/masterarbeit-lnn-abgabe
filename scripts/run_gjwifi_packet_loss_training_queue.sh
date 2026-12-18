#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/run_gjwifi_e1_cfc_train_iid30_loso.sh
bash scripts/run_gjwifi_e1_lstm_train_iid30_loso.sh
