#!/usr/bin/env bash
set -uo pipefail

queue_root="results/ehunam/runs/longrun_6d"
mkdir -p "${queue_root}"
queue_log="${queue_root}/queue.log"
failed_stages=()

run_stage() {
    local stage_name="$1"
    local settings_path="$2"
    local results_path="$3"
    shift 3

    local marker_path="${results_path}/.queue_complete"
    local stage_log="${results_path}/training.log"
    if [[ -f "${marker_path}" ]]; then
        echo "[$(date --iso-8601=seconds)] Skipping completed stage ${stage_name}" \
            | tee -a "${queue_log}"
        return
    fi

    mkdir -p "${results_path}"
    echo "[$(date --iso-8601=seconds)] Starting stage ${stage_name}" \
        | tee -a "${queue_log}" "${stage_log}"

    PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
        --settings "${settings_path}" \
        --results-dir "${results_path}" \
        "$@" 2>&1 | tee -a "${stage_log}"
    local command_status=${PIPESTATUS[0]}

    if [[ ${command_status} -eq 0 ]]; then
        touch "${marker_path}"
        echo "[$(date --iso-8601=seconds)] Finished stage ${stage_name}" \
            | tee -a "${queue_log}" "${stage_log}"
    else
        failed_stages+=("${stage_name}")
        echo "[$(date --iso-8601=seconds)] Stage ${stage_name} failed with status ${command_status}; continuing queue" \
            | tee -a "${queue_log}" "${stage_log}"
    fi
}

# Primary stages: complete LSTM LOSO, followed by one comparable seed for each
# continuous-time architecture on the representative subjects A, D, and F.
run_stage \
    "lstm_bucketed_seeds123_full_loso" \
    "configs/ehunam/longrun_6d/lstm_bucketed_seeds123_settings.json" \
    "${queue_root}/lstm_bucketed_seeds123"

run_stage \
    "cfc_bucketed_seed1_adf" \
    "configs/ehunam/longrun_6d/cfc_bucketed_seed1_settings.json" \
    "${queue_root}/cfc_bucketed_seed1" \
    --test-subject a --test-subject d --test-subject f

run_stage \
    "cfc_autoncp_bucketed_seed1_adf" \
    "configs/ehunam/longrun_6d/cfc_autoncp_bucketed_seed1_settings.json" \
    "${queue_root}/cfc_autoncp_bucketed_seed1" \
    --test-subject a --test-subject d --test-subject f

run_stage \
    "ltc_bucketed_seed1_adf" \
    "configs/ehunam/longrun_6d/ltc_bucketed_seed1_settings.json" \
    "${queue_root}/ltc_bucketed_seed1" \
    --test-subject a --test-subject d --test-subject f

# Reserve stages intentionally extend the queue beyond six days. They only run
# after every architecture has produced at least one comparable result.
run_stage \
    "cfc_bucketed_seeds23_adf" \
    "configs/ehunam/longrun_6d/cfc_bucketed_seeds23_settings.json" \
    "${queue_root}/cfc_bucketed_seeds23" \
    --test-subject a --test-subject d --test-subject f

run_stage \
    "cfc_autoncp_bucketed_seeds23_adf" \
    "configs/ehunam/longrun_6d/cfc_autoncp_bucketed_seeds23_settings.json" \
    "${queue_root}/cfc_autoncp_bucketed_seeds23" \
    --test-subject a --test-subject d --test-subject f

run_stage \
    "ltc_bucketed_seeds23_adf" \
    "configs/ehunam/longrun_6d/ltc_bucketed_seeds23_settings.json" \
    "${queue_root}/ltc_bucketed_seeds23" \
    --test-subject a --test-subject d --test-subject f

if (( ${#failed_stages[@]} > 0 )); then
    echo "[$(date --iso-8601=seconds)] Queue finished with failed stages: ${failed_stages[*]}" \
        | tee -a "${queue_log}"
    exit 1
fi

echo "[$(date --iso-8601=seconds)] Queue finished successfully" \
    | tee -a "${queue_log}"
