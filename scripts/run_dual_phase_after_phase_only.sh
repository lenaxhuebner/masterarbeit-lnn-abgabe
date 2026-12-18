#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 PHASE_ONLY_PID" >&2
    exit 2
fi

phase_only_pid="$1"
phase_only_results="results/ehunam/runs/screen_mlp_lstm_phase_lrt_seed1_fold_f"
dual_results="results/ehunam/runs/screen_dual_mlp_lstm_amplitude_phase_lrt_seed1_fold_f"
queue_log="${dual_results}/queue.log"

mkdir -p "${dual_results}"
echo "[$(date --iso-8601=seconds)] Waiting for phase-only PID ${phase_only_pid}" \
    | tee -a "${queue_log}"

while kill -0 "${phase_only_pid}" 2>/dev/null; do
    sleep 30
done

if [[ ! -f "${phase_only_results}/loso_summary.json" ]]; then
    echo "[$(date --iso-8601=seconds)] Phase-only run did not produce loso_summary.json; dual-encoder run not started" \
        | tee -a "${queue_log}"
    exit 1
fi

echo "[$(date --iso-8601=seconds)] Starting dual amplitude/phase encoder run" \
    | tee -a "${queue_log}"

PYTHONUNBUFFERED=1 .venv/bin/python -m src.experiments.ehunam.run loso \
    --settings configs/ehunam/screen_dual_mlp_lstm_amplitude_phase_lrt_seed1_fold_f_settings.json \
    --results-dir "${dual_results}" \
    --test-subject f 2>&1 | tee "${dual_results}/training.log"

echo "[$(date --iso-8601=seconds)] Dual amplitude/phase encoder run finished" \
    | tee -a "${queue_log}"
