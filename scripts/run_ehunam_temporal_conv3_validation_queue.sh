#!/usr/bin/env bash
set -uo pipefail

settings_path="configs/ehunam/validate_mlp_temporal_conv3_lstm_seeds12_settings.json"
queue_root="results/ehunam/runs/validate_mlp_temporal_conv3_lstm_seeds12_ad"
queue_log="${queue_root}/queue.log"
mkdir -p "${queue_root}"

for subject in a d; do
    fold_root="${queue_root}/fold_${subject}"
    marker_path="${fold_root}/.queue_complete"
    training_log="${fold_root}/training.log"

    if [[ -f "${marker_path}" ]]; then
        echo "[$(date --iso-8601=seconds)] Skipping completed fold ${subject}" \
            | tee -a "${queue_log}"
        continue
    fi

    mkdir -p "${fold_root}"
    echo "[$(date --iso-8601=seconds)] Starting fold ${subject}, seeds 1 and 2" \
        | tee -a "${queue_log}" "${training_log}"

    PYTHONUNBUFFERED=1 .venv/bin/python -u -m src.experiments.ehunam.run loso \
        --settings "${settings_path}" \
        --results-dir "${fold_root}" \
        --test-subject "${subject}" 2>&1 | tee -a "${training_log}"
    command_status=${PIPESTATUS[0]}

    if [[ ${command_status} -ne 0 ]]; then
        echo "[$(date --iso-8601=seconds)] Fold ${subject} failed with status ${command_status}" \
            | tee -a "${queue_log}" "${training_log}"
        exit "${command_status}"
    fi

    touch "${marker_path}"
    echo "[$(date --iso-8601=seconds)] Finished fold ${subject}" \
        | tee -a "${queue_log}" "${training_log}"
done

echo "[$(date --iso-8601=seconds)] Queue finished successfully" \
    | tee -a "${queue_log}"
