#!/usr/bin/env python3
"""Download all required files, then run the full ten-repeat original LSTM."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/reproduction'


def status(state, **details):
    value = {'state': state, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    temp = OUT / 'pipeline_status.tmp'
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(OUT / 'pipeline_status.json')
    print(json.dumps(value), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'pipeline.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status('downloading')
            with (OUT / 'download.log').open('a') as log:
                subprocess.run([str(ROOT / '.venv/bin/python'), '-u', str(ROOT / 'scripts/download_wimans_reproduction.py')],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not (OUT / 'smoke.json').exists():
                raise RuntimeError('GPU feasibility check has not passed')
            status('training')
            environment = dict(os.environ, TORCHINDUCTOR_CACHE_DIR='/tmp/wimans-inductor')
            with (OUT / 'train.log').open('a') as log:
                subprocess.run([str(ROOT / 'data/processed/wimans/env/bin/python'), '-u',
                                str(ROOT / 'scripts/run_wimans_reproduction.py')], cwd=ROOT,
                               env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
            status('complete', comparison=json.loads((OUT / 'comparison.json').read_text()))
        except BaseException:
            status('failed', error=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
