#!/usr/bin/env bash
set -euo pipefail

wait_pid="${1:-}"
results_root="results/ehunam/runs/weekend_lstm_aggregation_search"
mkdir -p "${results_root}"
log_path="${results_root}/queue.log"

if [[ -n "${wait_pid}" ]]; then
    while kill -0 "${wait_pid}" 2>/dev/null; do
        command_line="$(tr '\0' ' ' < "/proc/${wait_pid}/cmdline" 2>/dev/null || true)"
        if [[ "${command_line}" != *"saturation_mlp_lstm_summary_fulltrain"* ]]; then
            echo "[$(date --iso-8601=seconds)] PID ${wait_pid} no longer belongs to the saturation run" \
                | tee -a "${log_path}"
            break
        fi
        echo "[$(date --iso-8601=seconds)] Waiting for saturation PID ${wait_pid}" \
            | tee -a "${log_path}"
        sleep 30
    done
fi

echo "[$(date --iso-8601=seconds)] Starting adaptive weekend aggregation search" \
    | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python \
    -m src.experiments.ehunam.aggregation_weekend_search \
    --results-root "${results_root}" 2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished adaptive weekend aggregation search" \
    | tee -a "${log_path}"
