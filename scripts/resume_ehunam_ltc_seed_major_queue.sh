#!/usr/bin/env bash
set -uo pipefail
shopt -s nullglob

settings="configs/ehunam/final_mlp_ltc_fixed_lr_loso_seeds123_settings.json"
queue_root="results/ehunam/runs/final_mlp_ltc_fixed_lr_loso_seed_major"
queue_log="${queue_root}/training.log"
# Finish the missing seed-2 folds E/F/G first. Afterwards, continue the
# remaining A/D/F-priority queue. Completed combinations are skipped.
jobs=(e:2 f:2 g:2)
for subject in a d f b c e g; do
    for seed in 1 2 3; do
        jobs+=("${subject}:${seed}")
    done
done

mkdir -p "${queue_root}"
echo "[$(date --iso-8601=seconds)] Resuming LTC queue with E2/F2/G2 priority" \
    | tee -a "${queue_log}"

for job in "${jobs[@]}"; do
        subject="${job%%:*}"
        seed="${job##*:}"
        seed_results="${queue_root}/seed_${seed}"
        mkdir -p "${seed_results}"
        fold_results="${seed_results}/fold_test_${subject}"
        completed_summary=("${fold_results}"/ltc_seed"${seed}"_*_summary.json)

        if (( ${#completed_summary[@]} > 0 )); then
            echo "[$(date --iso-8601=seconds)] Skipping completed LTC seed ${seed}, subject ${subject}" \
                | tee -a "${queue_log}"
            continue
        fi

        echo "[$(date --iso-8601=seconds)] Starting LTC seed ${seed}, subject ${subject}" \
            | tee -a "${queue_log}"

        PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
            PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python \
            -m src.experiments.ehunam.run loso \
            --settings "${settings}" \
            --manifest-dir data/manifests/ehunam/loso \
            --results-dir "${seed_results}" \
            --seed "${seed}" \
            --test-subject "${subject}" 2>&1 | tee -a "${queue_log}"
        status=${PIPESTATUS[0]}

        if [[ ${status} -ne 0 ]]; then
            echo "[$(date --iso-8601=seconds)] LTC seed ${seed}, subject ${subject} failed with status ${status}" \
                | tee -a "${queue_log}"
            exit "${status}"
        fi

        echo "[$(date --iso-8601=seconds)] Finished LTC seed ${seed}, subject ${subject}" \
            | tee -a "${queue_log}"
done

for seed in 1 2 3; do
    touch "${queue_root}/seed_${seed}/.queue_complete"
done

echo "[$(date --iso-8601=seconds)] Resumed LTC E2/F2/G2-priority queue finished" \
    | tee -a "${queue_log}"
