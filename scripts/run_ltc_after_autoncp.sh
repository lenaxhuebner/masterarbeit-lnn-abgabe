#!/usr/bin/env bash
set -uo pipefail

autoncp_pid="${1:?Pass the running AutoNCP queue PID}"
autoncp_log="results/ehunam/runs/final_mlp_cfc_autoncp_fixed_lr_loso_seed_major/training.log"
wait_log="results/ehunam/runs/final_mlp_ltc_fixed_lr_loso_seed_major/wait_for_autoncp.log"

mkdir -p "$(dirname "${wait_log}")"
echo "[$(date --iso-8601=seconds)] Waiting for AutoNCP queue PID ${autoncp_pid}" \
    | tee -a "${wait_log}"

while kill -0 "${autoncp_pid}" 2>/dev/null; do
    sleep 60
done

if ! grep -q "AutoNCP seed-major queue finished" "${autoncp_log}"; then
    echo "[$(date --iso-8601=seconds)] AutoNCP did not finish successfully; LTC not started" \
        | tee -a "${wait_log}"
    exit 1
fi

echo "[$(date --iso-8601=seconds)] AutoNCP complete; starting LTC queue" \
    | tee -a "${wait_log}"
exec bash scripts/run_ehunam_ltc_seed_major_queue.sh
