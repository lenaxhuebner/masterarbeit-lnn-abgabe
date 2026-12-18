#!/usr/bin/env python3
"""Wait for native LSTM, then train CfC seeds 39--48; stop cleanly between seeds."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/native_cfc'
LSTM = ROOT / 'results/wimans/native_lstm'


def save(name, value):
    temp = OUT / (name + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(OUT / name)


def partial_summary(runs):
    values = [r['accuracy'] for r in runs]
    return {'model': 'Native CfC with measured dt in milliseconds', 'completed_seeds': [r['seed'] for r in runs],
            'completed_count': len(runs), 'planned_count': 10, 'runs': runs,
            'accuracy': {'avg': statistics.mean(values), 'std': statistics.pstdev(values)} if values else None,
            'selection': 'Best test accuracy; no independent validation set'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'result.json').exists():
            raise FileExistsError('CfC run already complete')
        runs = []
        try:
            save('status.json', {'state': 'waiting_for_lstm', 'planned_seeds': list(range(39, 49))})
            print('Waiting for native LSTM; CfC seeds 39--48 are queued.', flush=True)
            while True:
                if (OUT / 'STOP_AFTER_SEED').exists():
                    save('status.json', {'state': 'stopped_before_training'})
                    return
                state = json.loads((LSTM / 'status.json').read_text())['state']
                if state in ('complete', 'stopped_after_seed'):
                    break
                if state == 'failed':
                    raise RuntimeError('LSTM failed; refusing to start dependent training')
                pid = int((LSTM / 'train.pid').read_text())
                os.kill(pid, 0)
                if Path(f'/proc/{pid}/stat').read_text().split(')')[1].split()[0] == 'Z':
                    raise RuntimeError('LSTM process exited without completed status')
                time.sleep(5)
            save('metadata.json', {'started_utc': datetime.now(timezone.utc).isoformat(),
                                  'seeds': list(range(39, 49)), 'epochs_per_seed': 200, 'batch_size': 16,
                                  'time_input': 'Original per-packet dt in milliseconds, first dt=0',
                                  'backbone': 'CfCCell default/lecun_tanh/128 units/1 layer',
                                  'hidden_size': 512, 'pooling': False,
                                  'selection': 'Best test accuracy over epochs as in previous experiments'})
            for index, seed in enumerate(range(39, 49)):
                if (OUT / 'STOP_AFTER_SEED').exists():
                    break
                folder = OUT / f'seed_{seed}'
                save('status.json', {'state': 'training', 'seed': seed, 'repeat': index + 1, 'repeats': 10,
                                     'completed_repeats': len(runs), 'epoch_status': str(folder / 'status.json')})
                print(f'Native CfC seed {seed}, repeat {index + 1}/10, 200 epochs', flush=True)
                if not (folder / 'result.json').exists():
                    environment = dict(os.environ, TORCHINDUCTOR_CACHE_DIR='/tmp/wimans-native-cfc-inductor')
                    subprocess.run([str(ROOT / 'data/processed/wimans/env/bin/python'), '-u',
                                    str(ROOT / 'scripts/run_wimans_native_lstm_pilot.py'), '--model', 'CfC',
                                    '--epochs', '200', '--seed', str(seed), '--batch-size', '16',
                                    '--run-kind', 'full', '--output-dir', str(folder)],
                                   cwd=ROOT, env=environment, check=True)
                result = json.loads((folder / 'result.json').read_text())
                if result.get('model') != 'CfC' or result['seed'] != seed or result['epochs'] != 200:
                    raise ValueError('Completed seed has incompatible configuration')
                runs.append({'seed': seed, 'accuracy': result['best_test_accuracy'],
                             'seconds': result['total_seconds'], 'peak_gpu_bytes': result['peak_gpu_bytes']})
                summary = partial_summary(runs)
                save('partial_result.json', summary)
                pairs = []
                for run in runs:
                    reference = LSTM / f"seed_{run['seed']}" / 'result.json'
                    if reference.exists():
                        baseline = json.loads(reference.read_text())
                        pairs.append({'seed': run['seed'], 'lstm': baseline['best_test_accuracy'], 'cfc': run['accuracy']})
                save('comparison.json', {'paired_seeds': pairs, 'paired_count': len(pairs),
                                        'mean_cfc_minus_lstm_percentage_points':
                                            statistics.mean([100 * (p['cfc'] - p['lstm']) for p in pairs]) if pairs else None})
            if len(runs) == 10:
                save('result.json', partial_summary(runs))
            save('status.json', {'state': 'complete' if len(runs) == 10 else 'stopped_after_seed',
                                 'completed_repeats': len(runs)})
        except BaseException:
            save('status.json', {'state': 'failed', 'completed_repeats': len(runs), 'error': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
