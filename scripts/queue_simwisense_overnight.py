"""Run three fixed-split seeds of CfC and AutoNCP; reuse completed LSTM controls."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/simwisense/runs'
QUEUE = ROOT/'results/simwisense/overnight_three_models'
SEEDS = [42, 43, 44]


def save(name, value):
    tmp = QUEUE/(name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(QUEUE/name)


def status(stage, **values):
    save('status.json', dict(stage=stage, pid=os.getpid(),
        utc=datetime.now(timezone.utc).isoformat(), **values))


def main():
    QUEUE.mkdir(parents=True, exist_ok=True)
    runner = ROOT/'scripts/run_simwisense_lstm.py'
    snapshot = QUEUE/'runner_snapshot.py'
    snapshot.write_bytes(runner.read_bytes())
    reference = json.loads((BASE/'Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed42/config.json').read_text())
    jobs = [(model, seed) for seed in SEEDS for model in ['cfc', 'autoncp']]
    save('plan.json', dict(seeds=SEEDS, jobs=jobs, reused_lstm_seeds=SEEDS,
        learning_rate=.001, max_epochs=100, patience=20, min_delta=.001,
        time_unit='seconds, first delta zero', wiring_seed=22222,
        note='Same MLP and split. AutoNCP uses last motor logits, unlike attention readout of dense CfC and LSTM.'))
    results = []

    def collect(model, seed, run):
        assert json.loads((run/'status.json').read_text())['stage'] == 'completed'
        config = json.loads((run/'config.json').read_text())
        assert config['seed'] == seed
        if model != 'lstm':
            assert config['model_name'] == model
        for key in ['learning_rate', 'max_epochs', 'early_stopping', 'source_files',
                    'split_manifests', 'architecture_settings', 'batch_size']:
            assert config[key] == reference[key], (model, seed, key)
        comparison = json.loads((run/'comparison.json').read_text())
        assert comparison['exact_same_test_rows_verified']
        result = json.loads((run/'results.json').read_text())
        results.append(dict(model=model, seed=seed, run=str(run.relative_to(ROOT)), **result))
        save('partial_results.json', results)

    for seed in SEEDS:
        collect('lstm', seed, BASE/f'Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed{seed}')
    for index, (model, seed) in enumerate(jobs):
        if (QUEUE/'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs', next_model=model, next_seed=seed,
                   completed_new_runs=index, total_new_runs=len(jobs))
            return
        run = BASE/f'Classroom_m1_242_mlp_{model}_lr001_ep100_pat20_seed{seed}'
        if not (run/'results.json').exists():
            run.mkdir(parents=True, exist_ok=True)
            if (run/'process.json').exists() or (run/'metrics.jsonl').exists():
                raise RuntimeError(f'Existing unfinished run: {run}')
            command = [sys.executable, '-u', str(runner), '--model', model,
                '--seed', str(seed), '--learning-rate', '0.001', '--max-epochs', '100',
                '--early-patience', '20', '--early-min-delta', '0.001', '--run-dir', str(run)]
            (run/'runner_snapshot.py').write_bytes(runner.read_bytes())
            with (run/'train.log').open('a') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT)
                (run/'process.json').write_text(json.dumps(dict(training_pid=process.pid,
                    command=command, runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest()), indent=2))
                status('training', active_model=model, active_seed=seed,
                    training_pid=process.pid, completed_new_runs=index, total_new_runs=len(jobs))
                code = process.wait()
            if code != 0:
                raise RuntimeError(f'{model} seed{seed} exited {code}; see {run}/train.log')
        collect(model, seed, run)
    summary = dict(seeds=SEEDS, fixed_split=True, runs=results, models={},
        note='Sample std across three training seeds. Previously inspected test set; architecture-specific readout differs for AutoNCP. Same learning rate budget, no model-specific tuning.')
    for model in ['lstm', 'cfc', 'autoncp']:
        group = [r for r in results if r['model'] == model]
        summary['models'][model] = {metric: dict(
            mean=statistics.mean(r[metric] for r in group),
            sample_std=statistics.stdev(r[metric] for r in group))
            for metric in ['test_accuracy', 'test_macro_f1', 'test_weighted_f1']}
    save('summary.json', summary)
    status('completed', completed_new_runs=len(jobs), total_new_runs=len(jobs))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        QUEUE.mkdir(parents=True, exist_ok=True)
        status('failed', error=repr(error))
        traceback.print_exc()
        sys.exit(1)
