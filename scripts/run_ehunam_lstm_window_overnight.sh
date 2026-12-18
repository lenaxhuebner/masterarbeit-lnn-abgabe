#!/usr/bin/env bash
set -euo pipefail

log_path="results/ehunam/runs/window_overnight.log"
mkdir -p "$(dirname "$log_path")"
exec > >(tee -a "$log_path") 2>&1

echo "START window-length completion: $(date --iso-8601=seconds)"
bash scripts/run_ehunam_lstm_window_length_screen.sh

echo "START 1 s / 50% overlap: $(date --iso-8601=seconds)"
bash scripts/run_ehunam_lstm_window_overlap_screen.sh

echo "START 2 s / 50% overlap: $(date --iso-8601=seconds)"
bash scripts/run_ehunam_lstm_window_2s_overlap_screen.sh

echo "FINISHED overnight window experiments: $(date --iso-8601=seconds)"
