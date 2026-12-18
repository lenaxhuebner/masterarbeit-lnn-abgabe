#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

env PYTHONPATH=. .venv/bin/python -u \
    scripts/run_gjwifi_e1_lstm_validation_search.py "$@"
