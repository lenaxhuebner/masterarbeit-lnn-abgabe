#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"

confirmation_pid="${1:-}"
manifest_dir="data/manifests/nfs_fi/group_test_sample_validation_90_10"
normalization_dir="data/processed/nfs_fi/normalization/group_test_sample_validation_90_10"
results_base="results/nfs_fi/runs/loso"
queue_dir="${results_base}/weekend_queue"
master_log="${queue_dir}/queue.log"
mkdir -p "${queue_dir}"

log_message() {
    echo "[$(date --iso-8601=seconds)] $*" | tee -a "${master_log}"
}

if [[ -n "${confirmation_pid}" ]]; then
    log_message "Waiting for confirmation queue PID ${confirmation_pid}"
    while kill -0 "${confirmation_pid}" 2>/dev/null; do
        sleep 60
    done
    if ! grep -q "Weekend confirmation queue completed" \
        "results/nfs_fi/runs/weekend_confirmation/queue.log"; then
        log_message "Confirmation queue did not complete successfully; LOSO aborted"
        exit 1
    fi
fi

log_message "Preparing train-only normalization for all 19 folds"
for manifest in "${manifest_dir}"/fold_test_group_*.csv; do
    fold_name="$(basename "${manifest}" .csv)"
    normalization="${normalization_dir}/${fold_name}_train_standardization.npz"
    if [[ -f "${normalization}" ]]; then
        log_message "Normalization already exists for ${fold_name}"
        continue
    fi
    log_message "Computing normalization for ${fold_name}"
    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
        -m src.data.nfs_fi.normalization "${manifest}" \
        2>&1 | tee -a "${queue_dir}/normalization.log"
done

run_model_folds() {
    local model="$1"
    local settings="$2"
    local model_results="${results_base}/${model}_seed1_100epochs"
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
        log_message "Starting ${model} ${fold_name}"
        PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python -u \
            -m src.experiments.nfs_fi.run "${settings}" \
            --dataset "${manifest}" --results-dir "${fold_results}" \
            2>&1 | tee "${fold_results}/run_gpu.log"
        log_message "Finished ${model} ${fold_name}"
    done
}

run_model_folds \
    "lstm" \
    "configs/nfs_fi/final_mlp_lstm_group_loso_seed1_settings.json"
run_model_folds \
    "cfc" \
    "configs/nfs_fi/final_mlp_cfc_group_loso_seed1_settings.json"

PYTHONPATH=. .venv/bin/python scripts/aggregate_nfs_fi_loso.py \
    2>&1 | tee -a "${master_log}"
log_message "Full NFS-Fi LOSO queue completed"
