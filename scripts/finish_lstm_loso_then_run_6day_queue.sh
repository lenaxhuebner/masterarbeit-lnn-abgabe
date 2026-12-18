#!/usr/bin/env bash
set -euo pipefail

results_path="results/ehunam/runs/final_mlp_lstm_lr001_remaining_loso"
resume_path="${results_path}/resume_missing"
mkdir -p "${resume_path}"

run_missing_fold() {
    local stage_name="$1"
    local settings_path="$2"
    local subject="$3"
    local marker_path="${resume_path}/.${stage_name}_complete"
    local log_path="${resume_path}/${stage_name}.log"

    if [[ -f "${marker_path}" ]]; then
        echo "[$(date --iso-8601=seconds)] Skipping completed ${stage_name}" \
            | tee -a "${resume_path}/resume.log"
        return
    fi

    echo "[$(date --iso-8601=seconds)] Starting ${stage_name}" \
        | tee -a "${resume_path}/resume.log" "${log_path}"
    PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
        --settings "${settings_path}" \
        --results-dir "${results_path}" \
        --test-subject "${subject}" \
        2>&1 | tee -a "${log_path}"
    touch "${marker_path}"
    echo "[$(date --iso-8601=seconds)] Finished ${stage_name}" \
        | tee -a "${resume_path}/resume.log" "${log_path}"
}

# C already has complete results for seeds 1 and 2, so only seed 3 is added.
run_missing_fold \
    "fold_c_seed3" \
    "configs/ehunam/final_mlp_lstm_lr001_seed3_settings.json" \
    "c"

# E and G have no completed runs yet and therefore use all three seeds.
run_missing_fold \
    "fold_e_seeds123" \
    "configs/ehunam/final_mlp_lstm_lr001_remaining_loso_settings.json" \
    "e"

run_missing_fold \
    "fold_g_seeds123" \
    "configs/ehunam/final_mlp_lstm_lr001_remaining_loso_settings.json" \
    "g"

echo "[$(date --iso-8601=seconds)] Missing LSTM LOSO runs finished; starting bucketed long-run queue" \
    | tee -a "${resume_path}/resume.log"
exec bash scripts/run_ehunam_6day_bucketed_queue.sh
