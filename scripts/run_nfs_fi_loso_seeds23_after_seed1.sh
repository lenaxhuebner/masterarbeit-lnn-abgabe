#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

seed1_queue_pid="${1:?Pass the running seed-1 LOSO queue PID}"
manifest_dir="data/manifests/nfs_fi/group_test_sample_validation_90_10"
results_base="results/nfs_fi/runs/loso"
queue_dir="${results_base}/seeds23_queue"
master_log="${queue_dir}/queue.log"
mkdir -p "${queue_dir}"

log_message() {
    echo "[$(date --iso-8601=seconds)] $*" | tee -a "${master_log}"
}

log_message "Waiting for seed-1 LOSO queue PID ${seed1_queue_pid}"
while kill -0 "${seed1_queue_pid}" 2>/dev/null; do
    sleep 60
done
if ! grep -q "Full NFS-Fi LOSO queue completed" \
    "${results_base}/weekend_queue/queue.log"; then
    log_message "Seed-1 LOSO queue did not complete successfully; seeds 2/3 aborted"
    exit 1
fi

run_model_folds() {
    local model="$1"
    local settings="$2"
    local model_results="${results_base}/${model}_seeds23_100epochs"
    mkdir -p "${model_results}"
    for manifest in "${manifest_dir}"/fold_test_group_*.csv; do
        local fold_name
        local fold_results
        fold_name="$(basename "${manifest}" .csv)"
        fold_results="${model_results}/${fold_name}"
        mkdir -p "${fold_results}"
        if compgen -G "${fold_results}/${model}_seeds_*_summary.json" >/dev/null; then
            log_message "Skipping completed ${model} ${fold_name}"
            continue
        fi
        log_message "Starting ${model} seeds 2/3 ${fold_name}"
        PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
            -m src.experiments.nfs_fi.run "${settings}" \
            --dataset "${manifest}" --results-dir "${fold_results}" \
            2>&1 | tee "${fold_results}/run_gpu.log"
        log_message "Finished ${model} seeds 2/3 ${fold_name}"
    done
}

run_model_folds \
    "lstm" \
    "configs/nfs_fi/final_mlp_lstm_group_loso_seeds23_settings.json"
run_model_folds \
    "cfc" \
    "configs/nfs_fi/final_mlp_cfc_group_loso_seeds23_settings.json"

PYTHONPATH=. .venv/bin/python scripts/aggregate_nfs_fi_loso_seeds123.py \
    2>&1 | tee -a "${master_log}"
log_message "NFS-Fi LOSO seeds 1/2/3 queue completed"
