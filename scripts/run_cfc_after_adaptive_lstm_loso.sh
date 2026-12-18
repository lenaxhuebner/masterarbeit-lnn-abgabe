#!/usr/bin/env bash
set -euo pipefail

lstm_settings="configs/ehunam/final_mlp_lstm_adaptive_lr_loso_seeds123_settings.json"
lstm_results="results/ehunam/runs/final_mlp_lstm_adaptive_lr_loso_seeds123_logged"
cfc_settings="configs/ehunam/screen_mlp_cfc_summary_hidden39_layers2_settings.json"
cfc_results="results/ehunam/runs/screen_mlp_cfc_summary_hidden39_layers2_adaptive_logged"
queue_log="results/ehunam/runs/cfc_after_adaptive_lstm_queue.log"

mkdir -p "$(dirname "${queue_log}")" "${cfc_results}"
exec > >(tee -a "${queue_log}") 2>&1

echo "[$(date --iso-8601=seconds)] Waiting for the adaptive LSTM LOSO run."

# Die eckigen Klammern verhindern, dass pgrep seinen eigenen Suchprozess findet.
lstm_pattern="[s]rc.experiments.ehunam.run loso --settings ${lstm_settings}"
while pgrep -f "${lstm_pattern}" >/dev/null; do
    sleep 30
done

if [[ ! -f "${lstm_results}/loso_summary.json" ]]; then
    echo "[$(date --iso-8601=seconds)] LSTM process ended without loso_summary.json; CfC was not started."
    exit 1
fi

echo "[$(date --iso-8601=seconds)] LSTM LOSO completed; starting CfC fold F, seed 1."

set -o pipefail
.venv/bin/python -u -m src.experiments.ehunam.run loso \
    --settings "${cfc_settings}" \
    --test-subject f \
    --results-dir "${cfc_results}" \
    2>&1 | tee "${cfc_results}/training.log"

echo "[$(date --iso-8601=seconds)] CfC screening completed."
