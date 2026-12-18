"""Complete the fixed-split LSTM comparison for seeds 42, 43 and 44."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import statistics
import subprocess
import sys
import traceback
import argparse
import time

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'results/simwisense/lstm_three_seeds'
BASE = ROOT / 'results/simwisense/runs'
RUN_SUFFIX = ''
WAIT_FOR_QUEUE = None
MODEL = 'lstm'


def save(name, value):
    tmp = QUEUE / (name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(QUEUE / name)


def status(stage, **values):
    save('status.json', dict(stage=stage, pid=os.getpid(),
        utc=datetime.now(timezone.utc).isoformat(), **values))


def main():
    QUEUE.mkdir(parents=True, exist_ok=True)
    if WAIT_FOR_QUEUE is not None:
        status('waiting_for_queue', dependency=str(WAIT_FOR_QUEUE))
        while True:
            state = json.loads((WAIT_FOR_QUEUE/'status.json').read_text())
            if state['stage'] == 'completed':
                break
            if state['stage'] != 'training':
                raise RuntimeError(f'Dependency did not complete: {state}')
            try:
                os.kill(state['pid'], 0)
            except ProcessLookupError:
                raise RuntimeError('Dependency queue disappeared before completion')
            time.sleep(15)
    runner = ROOT / 'scripts/run_simwisense_lstm.py'
    results = []
    reference = json.loads((BASE/'Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed42/config.json').read_text())
    for seed in [42, 43, 44]:
        run = BASE / f'Classroom_m1_242_mlp_{MODEL}_lr001_ep100_pat20_seed{seed}{RUN_SUFFIX}'
        if not (run/'results.json').exists():
            run.mkdir(parents=True, exist_ok=True)
            # Refuse to overwrite a partial or independently running experiment.
            if (run/'process.json').exists() or (run/'metrics.jsonl').exists():
                raise RuntimeError(f'Existing unfinished run: {run}')
            command = [sys.executable, '-u', str(runner), '--model', MODEL, '--seed', str(seed),
                '--learning-rate', '0.001', '--max-epochs', '100',
                '--early-patience', '20', '--early-min-delta', '0.001',
                '--run-dir', str(run)]
            (run/'runner_snapshot.py').write_bytes(runner.read_bytes())
            with (run/'train.log').open('a') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT)
                (run/'process.json').write_text(json.dumps(dict(training_pid=process.pid,
                    command=command, runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest()), indent=2))
                status('training', active_seed=seed, training_pid=process.pid,
                       completed_seeds=[r['seed'] for r in results])
                code = process.wait()
            if code != 0:
                raise RuntimeError(f'Seed {seed} failed with exit code {code}; see {run}/train.log')
        state = json.loads((run/'status.json').read_text())
        assert state['stage'] == 'completed'
        config = json.loads((run/'config.json').read_text())
        assert config['seed'] == seed
        assert config.get('model_name', 'lstm') == MODEL
        for key in ['learning_rate', 'max_epochs', 'early_stopping', 'source_files',
                    'split_manifests', 'architecture_settings', 'batch_size']:
            assert config[key] == reference[key], (seed, key)
        comparison = json.loads((run/'comparison.json').read_text())
        assert comparison['exact_same_test_rows_verified']
        result = json.loads((run/'results.json').read_text())
        results.append(dict(seed=seed, run=str(run.relative_to(ROOT)), **result))
        save('partial_results.json', results)
    summary = dict(model=MODEL, seeds=[42, 43, 44], fixed_split=True, runs=results,
        note='Sample standard deviation across training seeds; same split and previously inspected test set. Not a new independent test. Same-seed repeat runs are not additional independent seeds.')
    for metric in ['test_accuracy', 'test_macro_f1', 'test_weighted_f1']:
        values = [r[metric] for r in results]
        summary[metric] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values))
    save('summary.json', summary)
    status('completed', completed_seeds=[42, 43, 44])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-dir', type=Path, default=QUEUE)
    parser.add_argument('--model', choices=['lstm', 'ltc'], default=MODEL)
    parser.add_argument('--run-suffix', default='')
    parser.add_argument('--wait-for-queue', type=Path)
    args = parser.parse_args()
    QUEUE = args.queue_dir.resolve()
    MODEL = args.model
    RUN_SUFFIX = args.run_suffix
    if '/' in RUN_SUFFIX or '\\' in RUN_SUFFIX:
        parser.error('Run suffix cannot contain path separators')
    WAIT_FOR_QUEUE = args.wait_for_queue.resolve() if args.wait_for_queue else None
    try:
        main()
    except Exception as error:
        QUEUE.mkdir(parents=True, exist_ok=True)
        status('failed', error=repr(error))
        traceback.print_exc()
        sys.exit(1)
