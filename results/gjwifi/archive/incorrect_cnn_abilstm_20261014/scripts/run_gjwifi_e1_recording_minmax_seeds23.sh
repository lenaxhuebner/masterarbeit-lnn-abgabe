#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

while pgrep -f '[r]un_gjwifi_overnight_screen.sh' >/dev/null; do
    sleep 30
done

settings="configs/gjwifi/paper_e1_cnn_abilstm_recording_minmax_seeds23_settings.json"
manifest_root="data/manifests/gjwifi/paper_6class/losocv/environment_1"
results_root="results/gjwifi/runs/paper_6class/recording_minmax_seeds23"

for subject in 01 02 03 04 05 06 07 08 09 10; do
    results_dir="${results_root}/e1_subject${subject}_cnn_abilstm"
    if find "${results_dir}" -maxdepth 1 -name 'lstm_seeds_*_summary.json' \
        -print -quit 2>/dev/null | grep -q .; then
        echo "Skipping completed seeds 2/3, E1 subject ${subject}"
        continue
    fi
    echo "Running seeds 2/3, E1 subject ${subject}"
    env PYTHONPATH=. .venv/bin/python -u -m src.experiments.gjwifi.run \
        "${settings}" \
        --dataset "${manifest_root}/fold_test_subject_${subject}.csv" \
        --results-dir "${results_dir}"
done
