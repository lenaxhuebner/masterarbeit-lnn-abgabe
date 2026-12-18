#!/usr/bin/env bash
set -uo pipefail

settings="configs/ehunam/final_mlp_cfc_autoncp_fixed_lr_loso_seeds123_settings.json"
queue_root="results/ehunam/runs/final_mlp_cfc_autoncp_fixed_lr_loso_seed_major"
queue_log="${queue_root}/training.log"

mkdir -p "${queue_root}"

for seed in 1 2 3; do
    seed_results="${queue_root}/seed_${seed}"
    marker="${seed_results}/.queue_complete"

    if [[ -f "${marker}" ]]; then
        echo "[$(date --iso-8601=seconds)] Seed ${seed} already complete; skipping" \
            | tee -a "${queue_log}"
        continue
    fi

    mkdir -p "${seed_results}"
    echo "[$(date --iso-8601=seconds)] Starting complete LOSO for seed ${seed}" \
        | tee -a "${queue_log}"

    PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python \
        -m src.experiments.ehunam.run loso \
        --settings "${settings}" \
        --manifest-dir data/manifests/ehunam/loso \
        --results-dir "${seed_results}" \
        --seed "${seed}" 2>&1 | tee -a "${queue_log}"
    status=${PIPESTATUS[0]}

    if [[ ${status} -ne 0 ]]; then
        echo "[$(date --iso-8601=seconds)] Seed ${seed} failed with status ${status}" \
            | tee -a "${queue_log}"
        exit "${status}"
    fi

    touch "${marker}"
    echo "[$(date --iso-8601=seconds)] Finished complete LOSO for seed ${seed}" \
        | tee -a "${queue_log}"
done

echo "[$(date --iso-8601=seconds)] AutoNCP seed-major queue finished" \
    | tee -a "${queue_log}"
