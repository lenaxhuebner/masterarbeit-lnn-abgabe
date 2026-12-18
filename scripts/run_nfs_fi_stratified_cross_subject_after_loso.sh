#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

loso_queue_pid="${1:?Pass the running three-seed LOSO queue PID}"
manifest_dir="data/manifests/nfs_fi/environment_stratified_group_5fold_90_10"
results_base="results/nfs_fi/runs/environment_stratified_cross_subject_5fold"
queue_dir="${results_base}/queue"
master_log="${queue_dir}/queue.log"
mkdir -p "${queue_dir}"

log_message() {
    echo "[$(date --iso-8601=seconds)] $*" | tee -a "${master_log}"
}

log_message "Waiting for three-seed LOSO queue PID ${loso_queue_pid}"
while kill -0 "${loso_queue_pid}" 2>/dev/null; do
    sleep 60
done
if ! grep -q "NFS-Fi LOSO seeds 1/2/3 queue completed" \
    "results/nfs_fi/runs/loso/seeds23_queue/queue.log"; then
    log_message "Three-seed LOSO queue did not complete successfully; stratified run aborted"
    exit 1
fi

for manifest in "${manifest_dir}"/fold_*.csv; do
    normalization_path="data/processed/nfs_fi/normalization/$(basename "${manifest_dir}")/$(basename "${manifest}" .csv)_train_standardization.npz"
    if [[ -f "${normalization_path}" ]]; then
        log_message "Skipping existing normalization for $(basename "${manifest}" .csv)"
        continue
    fi
    log_message "Computing normalization for $(basename "${manifest}" .csv)"
    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
        -m src.data.nfs_fi.normalization "${manifest}" 2>&1 | tee -a "${master_log}"
done

run_model_folds() {
    local model="$1"
    local settings="$2"
    local model_results="${results_base}/${model}_seed1_100epochs"
    mkdir -p "${model_results}"
    for manifest in "${manifest_dir}"/fold_*.csv; do
        local fold_name
        local fold_results
        fold_name="$(basename "${manifest}" .csv)"
        fold_results="${model_results}/${fold_name}"
        mkdir -p "${fold_results}"
        if compgen -G "${fold_results}/${model}_seed1_*_summary.json" >/dev/null; then
            log_message "Skipping completed ${model} ${fold_name}"
            continue
        fi
        log_message "Starting ${model} seed 1 ${fold_name}"
        PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
            -m src.experiments.nfs_fi.run "${settings}" \
            --dataset "${manifest}" --results-dir "${fold_results}" \
            2>&1 | tee "${fold_results}/run_gpu.log"
        log_message "Finished ${model} seed 1 ${fold_name}"
    done
}

run_model_folds \
    "lstm" \
    "configs/nfs_fi/stratified_cross_subject_5fold_lstm_seed1_settings.json"
run_model_folds \
    "cfc" \
    "configs/nfs_fi/stratified_cross_subject_5fold_cfc_seed1_settings.json"

PYTHONPATH=. .venv/bin/python scripts/aggregate_nfs_fi_loso.py \
    --base-dir "${results_base}" --expected-folds 5 \
    2>&1 | tee -a "${master_log}"
log_message "NFS-Fi environment-stratified five-fold comparison completed"
