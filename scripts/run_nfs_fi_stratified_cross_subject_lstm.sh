#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

manifest_dir="data/manifests/nfs_fi/environment_stratified_group_5fold_90_10"
results_base="results/nfs_fi/runs/environment_stratified_cross_subject_5fold"
model_results="${results_base}/lstm_seed1_100epochs"
queue_dir="${results_base}/queue"
master_log="${queue_dir}/lstm_queue.log"
settings="configs/nfs_fi/stratified_cross_subject_5fold_lstm_seed1_settings.json"
mkdir -p "${queue_dir}" "${model_results}"

log_message() {
    echo "[$(date --iso-8601=seconds)] $*" | tee -a "${master_log}"
}

log_message "Starting NFS-Fi environment-stratified LSTM five-fold run"

for manifest in "${manifest_dir}"/fold_*.csv; do
    fold_name="$(basename "${manifest}" .csv)"
    normalization_path="data/processed/nfs_fi/normalization/$(basename "${manifest_dir}")/${fold_name}_train_standardization.npz"
    if [[ -f "${normalization_path}" ]]; then
        log_message "Skipping existing normalization for ${fold_name}"
        continue
    fi
    log_message "Computing normalization for ${fold_name}"
    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
        -m src.data.nfs_fi.normalization "${manifest}" 2>&1 | tee -a "${master_log}"
done

for manifest in "${manifest_dir}"/fold_*.csv; do
    fold_name="$(basename "${manifest}" .csv)"
    fold_results="${model_results}/${fold_name}"
    mkdir -p "${fold_results}"
    if compgen -G "${fold_results}/lstm_seed1_*_summary.json" >/dev/null; then
        log_message "Skipping completed LSTM ${fold_name}"
        continue
    fi
    log_message "Starting LSTM seed 1 ${fold_name}"
    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
        -m src.experiments.nfs_fi.run "${settings}" \
        --dataset "${manifest}" --results-dir "${fold_results}" \
        2>&1 | tee "${fold_results}/run_gpu.log"
    log_message "Finished LSTM seed 1 ${fold_name}"
done

log_message "NFS-Fi environment-stratified LSTM five-fold run completed"
