"""Wait for the current selective preparation, then launch the original CNN."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simwisense'


def write(stage, **kwargs):
    tmp = OUT / 'queue_status.json.tmp'
    tmp.write_text(json.dumps(dict(stage=stage, pid=os.getpid(),
        utc=datetime.now(timezone.utc).isoformat(), **kwargs), indent=2))
    tmp.replace(OUT / 'queue_status.json')


def main():
    write('waiting_for_preparation')
    while True:
        path = OUT / 'preparation_status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get('stage') == 'failed':
            write('failed', reason='Data preparation failed', detail=state)
            return 1
        if state.get('stage') == 'completed':
            break
        if (OUT / 'STOP').exists():
            write('stopped_before_training')
            return 0
        processes = OUT / 'processes.json'
        if processes.exists():
            info = json.loads(processes.read_text())
            pid = info.get('preparation_pid')
            live = False
            if pid:
                try:
                    command = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
                    live = b'prepare_simwisense_reproduction.py' in command
                except FileNotFoundError:
                    pass
            if not live:
                # Resume completed classes if the interactive launch disappears.
                # Explicit failed status above is never silently retried.
                with (OUT / 'setup/preparation.log').open('a') as log:
                    preparation = subprocess.Popen(
                        [sys.executable, '-u', str(ROOT / 'scripts/prepare_simwisense_reproduction.py')],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                info['preparation_pid'] = preparation.pid
                processes.write_text(json.dumps(info, indent=2))
                write('preparation_resumed', preparation_pid=preparation.pid)
        time.sleep(10)
    if (OUT / 'STOP').exists():
        write('stopped_before_training')
        return 0
    smoke = OUT / 'setup/model_smoke.json'
    if not smoke.exists() or not json.loads(smoke.read_text()).get('passed'):
        write('failed', reason='Full training requires a successful real-data model smoke test')
        return 1
    write('training')
    run = OUT / 'runs/Classroom_m1_242_seed42'
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'train.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/run_simwisense_reproduction.py')],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        (run / 'process.json').write_text(json.dumps({'queue_pid': os.getpid(), 'training_pid': process.pid}))
        result = process.wait()
    if result:
        path = run / 'status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        state.update(stage='failed', returncode=result,
                     ended_utc=datetime.now(timezone.utc).isoformat())
        path.write_text(json.dumps(state, indent=2))
    write('completed' if result == 0 else 'failed', returncode=result)
    return result


if __name__ == '__main__':
    sys.exit(main())
