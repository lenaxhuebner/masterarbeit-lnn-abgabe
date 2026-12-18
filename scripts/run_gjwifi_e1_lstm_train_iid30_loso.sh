#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

manifest_root="data/manifests/gjwifi/paper_6class/losocv/environment_1"
results_root="results/gjwifi/runs/packet_loss_training/e1/mlp_lstm_t04_train_iid30"
settings="configs/gjwifi/e1_mlp_lstm_t04_loso_train_iid30_seed1_settings.json"

for subject in 01 02 03 04 05 06 07 08 09 10; do
    results_dir="${results_root}/subject_${subject}"
    if find "${results_dir}" -maxdepth 1 -name 'lstm_seed1_*_summary.json' \
        -print -quit 2>/dev/null | grep -q .; then
        echo "Skipping completed LSTM IID-30 training, subject ${subject}"
        continue
    fi
    echo "Running LSTM IID-30 training, E1 test subject ${subject}"
    env PYTHONPATH=. .venv/bin/python -u -m src.experiments.gjwifi.run \
        "${settings}" \
        --dataset "${manifest_root}/fold_test_subject_${subject}.csv" \
        --results-dir "${results_dir}"
done
