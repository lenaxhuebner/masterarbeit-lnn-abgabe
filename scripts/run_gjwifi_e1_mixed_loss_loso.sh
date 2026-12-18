#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

manifest_root="data/manifests/gjwifi/paper_6class/losocv/environment_1"
results_root="results/gjwifi/runs/packet_loss_training/e1"
experiments=(
    "mlp_cfc_t04_train_mixed_loss:configs/gjwifi/e1_mlp_cfc_t04_loso_train_mixed_loss_seed1_settings.json:cfc"
    "mlp_lstm_t04_train_mixed_loss:configs/gjwifi/e1_mlp_lstm_t04_loso_train_mixed_loss_seed1_settings.json:lstm"
)

for entry in "${experiments[@]}"; do
    experiment="${entry%%:*}"
    remainder="${entry#*:}"
    settings="${remainder%%:*}"
    model="${remainder##*:}"
    for subject in 01 02 03 04 05 06 07 08 09 10; do
        results_dir="${results_root}/${experiment}/subject_${subject}"
        if find "${results_dir}" -maxdepth 1 -name "${model}_seed1_*_summary.json" \
            -print -quit 2>/dev/null | grep -q .; then
            echo "Skipping completed ${model} mixed-loss training, subject ${subject}"
            continue
        fi
        echo "Running ${model} mixed-loss training, E1 test subject ${subject}"
        env PYTHONPATH=. .venv/bin/python -u -m src.experiments.gjwifi.run \
            "${settings}" \
            --dataset "${manifest_root}/fold_test_subject_${subject}.csv" \
            --results-dir "${results_dir}"
    done
done
