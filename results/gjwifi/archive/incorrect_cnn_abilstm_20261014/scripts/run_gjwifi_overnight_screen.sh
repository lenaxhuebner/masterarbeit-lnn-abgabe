#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

while pgrep -f '[r]un_gjwifi_e1_recording_minmax_remaining.sh' >/dev/null; do
    sleep 30
done

manifest_root="data/manifests/gjwifi/paper_6class/losocv/environment_1"
results_root="results/gjwifi/runs/paper_6class/overnight_screen"
variants=(
    "recording_minmax_focal1:configs/gjwifi/screen_recording_minmax_focal1_settings.json"
    "recording_minmax_head64:configs/gjwifi/screen_recording_minmax_head64_settings.json"
    "recording_minmax_head64_focal1:configs/gjwifi/screen_recording_minmax_head64_focal1_settings.json"
    "recording_minmax_mlp:configs/gjwifi/screen_recording_minmax_mlp_settings.json"
    "window_minmax_cnn:configs/gjwifi/screen_window_minmax_cnn_settings.json"
)

for entry in "${variants[@]}"; do
    variant="${entry%%:*}"
    settings="${entry#*:}"
    for subject in 01 02 03 04 05 06 07 08 09 10; do
        results_dir="${results_root}/${variant}/subject_${subject}"
        if find "${results_dir}" -maxdepth 1 -name 'lstm_seed1_*_summary.json' \
            -print -quit 2>/dev/null | grep -q .; then
            echo "Skipping completed ${variant}, subject ${subject}"
            continue
        fi
        echo "Running ${variant}, E1 subject ${subject}"
        env PYTHONPATH=. .venv/bin/python -u -m src.experiments.gjwifi.run \
            "${settings}" \
            --dataset "${manifest_root}/fold_test_subject_${subject}.csv" \
            --results-dir "${results_dir}"
    done
done

env PYTHONPATH=. .venv/bin/python scripts/aggregate_gjwifi_overnight.py
