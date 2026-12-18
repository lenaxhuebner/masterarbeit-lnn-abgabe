#!/usr/bin/env bash
set -euo pipefail

output_path="results/ehunam/benchmarks/cfc_cell_static_torch_compile.json"
log_path="results/ehunam/benchmarks/cfc_cell_static_torch_compile.log"
mkdir -p "$(dirname "${output_path}")"

echo "[$(date --iso-8601=seconds)] Starting CfC torch.compile benchmark" \
    | tee -a "${log_path}"
PYTHONUNBUFFERED=1 .venv/bin/python \
    -m src.analysis.benchmark_ehunam_cfc_compile \
    --output "${output_path}" \
    --sample-count 96 \
    --batch-size 8 \
    --benchmark-batch-count 4 \
    --bucket-size-multiplier 10 \
    --repeats 3 \
    --compile-backend inductor \
    --compile-mode default \
    --compile-scope cells \
    --no-dynamic \
    2>&1 | tee -a "${log_path}"
echo "[$(date --iso-8601=seconds)] Finished CfC torch.compile benchmark" \
    | tee -a "${log_path}"
