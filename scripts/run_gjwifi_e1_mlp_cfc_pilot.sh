#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

settings="configs/gjwifi/e1_mlp_cfc_recording_minmax_seed1_settings.json"
manifest_root="data/manifests/gjwifi/paper_6class/losocv/environment_1"
results_root="results/gjwifi/runs/model_comparison/e1/mlp_cfc"

# Dieselben drei LOSO-Testpersonen wie beim MLP-LSTM-Pilot:
# Person 04 = schwierig, Person 10 = mittel, Person 03 = leicht.
for subject in 04 10 03; do
    results_dir="${results_root}/subject_${subject}"
    if find "${results_dir}" -maxdepth 1 -name 'cfc_seed1_*_summary.json' \
        -print -quit 2>/dev/null | grep -q .; then
        echo "Skipping completed MLP-CfC, subject ${subject}"
        continue
    fi
    echo "Running MLP-CfC pilot, E1 subject ${subject}"
    env PYTHONPATH=. .venv/bin/python -u -m src.experiments.gjwifi.run \
        "${settings}" \
        --dataset "${manifest_root}/fold_test_subject_${subject}.csv" \
        --results-dir "${results_dir}"
done
