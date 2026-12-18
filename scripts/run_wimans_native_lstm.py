#!/usr/bin/env python3
"""Ten independent full native-packet LSTM runs, preserving the completed pilot."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/native_lstm'


def save(name, value):
    temp = OUT / (name + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'train.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'result.json').exists():
            raise FileExistsError('Full results already exist; refusing to overwrite')
        seeds = list(range(39, 49))
        save('metadata.json', {
            'started_utc': datetime.now(timezone.utc).isoformat(), 'seeds': seeds,
            'epochs_per_seed': 200, 'batch_size': 16,
            'input': 'Every native CSI amplitude packet; dataset-wide exact raw/export audit passed',
            'pooling': False, 'time_input': False,
            'split': 'Same 1504/377 recording split as original reproduction',
            'selection': 'Best test accuracy; original test-based selection retained',
            'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'single_run_sha256': hashlib.sha256((ROOT / 'scripts/run_wimans_native_lstm_pilot.py').read_bytes()).hexdigest(),
        })
        runs = []
        try:
            for repeat, seed in enumerate(seeds):
                folder = OUT / f'seed_{seed}'
                save('status.json', {'state': 'training', 'repeat': repeat + 1, 'repeats': len(seeds),
                                     'seed': seed, 'completed_repeats': len(runs),
                                     'epoch_status': str(folder / 'status.json')})
                print(f'=== Native LSTM repeat {repeat + 1}/{len(seeds)}, seed {seed}, 200 epochs ===', flush=True)
                if not (folder / 'result.json').exists():
                    subprocess.run([
                        str(ROOT / 'data/processed/wimans/env/bin/python'), '-u',
                        str(ROOT / 'scripts/run_wimans_native_lstm_pilot.py'),
                        '--epochs', '200', '--batch-size', '16', '--seed', str(seed),
                        '--output-dir', str(folder), '--run-kind', 'full',
                    ], cwd=ROOT, check=True)
                result = json.loads((folder / 'result.json').read_text())
                if result['seed'] != seed or result['epochs'] != 200 or result['purpose'] != 'full':
                    raise ValueError('Existing seed result does not match full-run configuration')
                runs.append({'seed': seed, 'accuracy': result['best_test_accuracy'],
                             'seconds': result['total_seconds'], 'peak_gpu_bytes': result['peak_gpu_bytes']})
                save('completed_runs.json', runs)
            values = [r['accuracy'] for r in runs]
            result = {'model': 'Native-packet LSTM', 'runs': runs,
                      'accuracy': {'avg': statistics.mean(values), 'std': statistics.pstdev(values)},
                      'selection': 'Best test accuracy over epochs; not independent test evaluation',
                      'total_training_seconds': sum(r['seconds'] for r in runs)}
            save('result.json', result)
            reference = json.loads((ROOT / 'results/wimans/reproduction/result.json').read_text())
            save('comparison.json', {
                'pooled_lstm_accuracy_percent': 100 * reference['accuracy']['avg'],
                'native_lstm_accuracy_percent': 100 * result['accuracy']['avg'],
                'native_lstm_std_percentage_points': 100 * result['accuracy']['std'],
                'difference_percentage_points': 100 * (result['accuracy']['avg'] - reference['accuracy']['avg']),
                'changes': ['No pooling', 'Batch 16 instead of 128', 'Packed sequences, padding excluded from BN and LSTM'],
            })
            save('status.json', {'state': 'complete', 'completed_repeats': len(runs)})
        except BaseException:
            save('status.json', {'state': 'failed', 'completed_repeats': len(runs), 'error': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
