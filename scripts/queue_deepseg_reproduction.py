"""Continue with the state model after the running full classification experiment."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/deepseg'


def write(stage, **extra):
    state = dict(stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **extra)
    tmp = OUT / 'queue_status.json.tmp'
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(OUT / 'queue_status.json')


def main():
    first = OUT / 'runs/classification_original_seed10'
    write('waiting_for_classification', waiting_for=str(first))
    while True:
        status = json.loads((first / 'status.json').read_text())
        if status['stage'] == 'failed':
            write('failed', reason='Classification failed; state training not started')
            return 1
        if status['stage'] == 'completed':
            break
        # Detect a killed process instead of waiting indefinitely for stale status.
        pid = json.loads((first / 'process.json').read_text())['wrapper_pid']
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            write('failed', reason='Classification process disappeared before completion')
            return 1
        time.sleep(15)
    if (OUT / 'STOP_AFTER_CURRENT').exists():
        write('stopped_between_stages')
        return 0
    smoke = json.loads((OUT / 'runs/smoke_state_01/status.json').read_text())
    if smoke['stage'] != 'completed':
        write('failed', reason='State-model smoke test did not complete successfully')
        return 1
    write('training_state_model')
    command = [sys.executable, str(ROOT / 'scripts/run_deepseg_original.py'),
               '--stage', 'state', '--epochs', '1600',
               '--run-dir', str(OUT / 'runs/state_original_seed10')]
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        write('failed', reason='State-model training failed', returncode=result.returncode)
        return result.returncode
    write('foundation_models_completed',
          remaining='Automatic segmentation, frozen-classifier evaluation and feedback iteration are not yet executed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
