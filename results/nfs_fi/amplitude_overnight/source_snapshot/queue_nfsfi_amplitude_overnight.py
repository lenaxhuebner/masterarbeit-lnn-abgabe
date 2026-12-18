"""Follow the active difference confirmation with fixed cross-person and raw-amplitude controls."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import run_nfsfi_validation_comparison as base

ROOT = base.ROOT
OUT = ROOT / 'results/nfs_fi/amplitude_overnight'
PREDECESSOR = ROOT / 'results/nfs_fi/amplitude_difference_confirmation_target1'
SPLITS = ROOT / 'results/nfs_fi/overnight_mean_time'
NORMALIZED = ROOT / 'results/nfs_fi/normalization_confirmation_target1'
CASES = [('gru_no_time', 'gru', 'no_embedding'),
         ('cfc_real', 'cfc', 'no_embedding'),
         ('cfc_constant', 'cfc', 'no_embedding_constant')]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(stage, **extra):
    base.save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **extra))


def jobs():
    # Seed-major order provides coverage of all four other targets first.
    return [dict(study=study, feature=feature, target=target, seed=seed, case=name,
                 kind=kind, time_mode=mode)
            for study, feature, targets in [
                ('differences', 'amplitude_difference', [2, 3, 4, 5]),
                ('raw_amplitude_control', 'amplitude', [1])]
            for seed in [10, 11, 12] for target in targets for name, kind, mode in CASES]


def folder(job):
    return OUT / job['study'] / f"target_{job['target']:02d}" / f"seed_{job['seed']}"


def split(job):
    return SPLITS / f"target_{job['target']:02d}" / 'splits.json'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__).resolve(), ROOT / 'scripts/run_nfsfi_validation_comparison.py']
    paths += [SPLITS / f'target_{target:02d}/splits.json' for target in range(1, 6)]
    for target in range(1, 6):
        data = json.loads((SPLITS / f'target_{target:02d}/splits.json').read_text())
        ids = {k: {r['id'] for r in v} for k, v in data.items()}
        assert all(len(ids[k]) == len(v) for k, v in data.items())
        assert ids['replay'] <= ids['source_train']
        groups = ['source_train', 'source_val', 'target_train', 'target_val', 'target_test']
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                assert not ids[a] & ids[b], (target, a, b)
    protocol = dict(
        planned_new_runs=len(jobs()), seeds=[10, 11, 12], predecessor=str(PREDECESSOR),
        jobs=jobs(), file_sha256={str(p.relative_to(ROOT)): digest(p) for p in paths},
        unchanged=dict(readout='mean', pretraining_epochs=50, finetuning_epochs=200,
                       gru_pt_lr=.001, gru_pt_wd=.01, cfc_pt_lr=.0001, cfc_pt_wd=.001,
                       ft_mlp_lr=.003, ft_temporal_lr=.0009, ft_wd=.001),
        selection='Minimum source-validation loss, then minimum target-validation loss; final selected test only',
        differences='Targets 2-5 extend unchanged target-1 protocol: 117 adjacent differences plus zero channel, first vector zero',
        raw_amplitude='Target 1: 117 existing amplitude values; no additional sequence zscore, no differencing. Compare with existing normalized117-input runs, same seeds/split/architecture/init.',
        exclusions='No RSSI, phase, time embedding, loss augmentation, time-input GRU, or hyperparameter search',
        direct_time='CfC real versus retrained constant control; constant estimated only from positive source-train intervals',
        aggregation='Seed mean and sample SD per target; equal target weights for cross-target summaries. Seeds are not independent people.',
        caveats='Exploratory previously inspected test splits; original official domain amplitude scaling retained. Target 4 small support. No promised time advantage.',
        safeguards='Wait for predecessor completed9/9, serial workers, >=3GiB free GPU, >=1GiB free disk; STOP_AFTER_CURRENT stops before next job')
    path = OUT / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Protocol or source changed'
    else:
        base.save(path, protocol)
        snap = OUT / 'source_snapshot'
        snap.mkdir(exist_ok=True)
        for p in paths[:2]:
            shutil.copy2(p, snap / p.name)


def stats(values):
    return dict(n=len(values), mean=float(np.mean(values)),
                sample_std=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def aggregate():
    rows = []
    for job in jobs():
        path = folder(job) / job['case'] / 'results.json'
        if path.exists():
            result = json.loads(path.read_text())
            rows.append(dict(**job, path=str(path), **{
                k: result[k] for k in ['test_accuracy', 'test_macro_f1', 'test_samples']}))
    metrics = ['test_accuracy', 'test_macro_f1']
    grouped = []
    for study, targets in [('differences', [2, 3, 4, 5]), ('raw_amplitude_control', [1])]:
        for target in targets:
            for case, _, _ in CASES:
                subset = [r for r in rows if (r['study'], r['target'], r['case']) == (study, target, case)]
                if subset:
                    grouped.append(dict(study=study, target=target, case=case,
                                        **{m: stats([r[m] for r in subset]) for m in metrics}))
    paired = []
    for job in jobs():
        if job['case'] != 'cfc_constant':
            continue
        pair = {r['case']: r for r in rows if (r['study'], r['target'], r['seed']) ==
                (job['study'], job['target'], job['seed'])}
        if 'cfc_real' in pair and 'cfc_constant' in pair:
            paired.append(dict(study=job['study'], target=job['target'], seed=job['seed'],
                               **{m: pair['cfc_real'][m] - pair['cfc_constant'][m] for m in metrics}))
    normalization_pairs = []
    for r in rows:
        if r['study'] != 'raw_amplitude_control':
            continue
        case = 'gru' if r['case'] == 'gru_no_time' else r['case']
        norm = ((ROOT / 'results/nfs_fi/normalized_amplitude_target1_seed10') if r['seed'] == 10
                else NORMALIZED / f"seed_{r['seed']}") / case
        cfg = json.loads((folder(r) / r['case'] / 'config.json').read_text())
        ref = json.loads((norm / 'config.json').read_text())
        for key in ['common_initial_sha256', 'splits_sha256', 'model', 'seed',
                    'pt_epochs', 'ft_epochs', 'pt_lr', 'pt_weight_decay', 'readout',
                    'parameter_count', 'ft_mlp_lr', 'ft_temporal_lr', 'ft_weight_decay', 'timing_control']:
            assert cfg[key] == ref[key], ('normalization_pair', key, r)
        if 'full_initial_sha256' in ref:
            assert cfg['full_initial_sha256'] == ref['full_initial_sha256']
        result = json.loads((norm / 'results.json').read_text())
        normalization_pairs.append(dict(case=r['case'], seed=r['seed'],
                                        full_initial_hash_available='full_initial_sha256' in ref,
                                        **{m: r[m] - result[m] for m in metrics}))
    all_differences = [r for r in rows if r['study'] == 'differences']
    previous = json.loads((PREDECESSOR / 'summary.json').read_text())
    for r in previous['results']:
        all_differences.append(dict(target=1, seed=r['seed'], case=r['condition'],
                                    **{m: r['result'][m] for m in metrics}))
    difference_targets = []
    for target in range(1, 6):
        for case, _, _ in CASES:
            subset = [r for r in all_differences if (r['target'], r['case']) == (target, case)]
            if subset:
                difference_targets.append(dict(target=target, case=case,
                    **{m: stats([r[m] for r in subset]) for m in metrics}))
    overall = {}
    for case, _, _ in CASES:
        complete = [r for r in difference_targets if r['case'] == case and r['test_accuracy']['n'] == 3]
        if len(complete) == 5:
            overall[case] = {m: float(np.mean([r[m]['mean'] for r in complete])) for m in metrics}
    base.save(OUT / 'summary.json', dict(completed=len(rows), planned=45, results=rows,
        per_target=grouped, cfc_real_minus_constant=paired,
        raw_minus_normalized=normalization_pairs,
        differences_all_five_targets=difference_targets,
        differences_equal_target_mean_complete_only=overall,
        target1_differences_summary=str(PREDECESSOR / 'summary.json'),
        note='Partial groups are not final comparisons. Target1 difference results reused by reference.'))
    return len(rows)


def worker(job):
    base.OUT = folder(job)
    base.run(job['kind'], readout='mean',
             pt_lr=.001 if job['kind'] == 'gru' else .0001,
             pt_weight_decay=.01 if job['kind'] == 'gru' else .001,
             run_name=job['case'], baseline_config=base.OUT / 'gru_no_time/config.json',
             seed=job['seed'], splits_override=split(job),
             time_mode=job['time_mode'], feature_mode=job['feature'])


def main(job_index=None, prepare_only=False):
    if job_index is not None:
        worker(jobs()[job_index])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        aggregate()
        if prepare_only:
            return
        started = time.monotonic()
        while True:
            if (OUT / 'STOP_AFTER_CURRENT').exists():
                status('stopped_between_runs')
                return
            previous = json.loads((PREDECESSOR / 'queue_status.json').read_text())
            if previous['stage'] == 'completed':
                assert previous['completed'] == 9
                break
            if previous['stage'] in ['failed', 'stopped_between_runs']:
                raise RuntimeError(f'Predecessor did not complete: {previous}')
            status('waiting_for_predecessor', predecessor=previous, completed=aggregate(), planned=45)
            time.sleep(20)
        for index, job in enumerate(jobs()):
            run = folder(job) / job['case']
            if (run / 'results.json').exists():
                continue
            if (run / 'metrics.jsonl').exists():
                raise RuntimeError(f'Refusing incomplete existing run: {run}')
            while True:
                if (OUT / 'STOP_AFTER_CURRENT').exists():
                    status('stopped_between_runs', next_job=job)
                    return
                if shutil.disk_usage(ROOT).free < 1024 ** 3:
                    raise RuntimeError('Less than 1GiB free disk reserve')
                free = int(subprocess.check_output(
                    ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                    text=True).splitlines()[0])
                if free >= 3072:
                    break
                status('waiting_for_gpu_memory', job=job, free_mib=free)
                time.sleep(20)
            log_path = OUT / 'logs' / f"{index:02d}_{job['study']}_target{job['target']}_seed{job['seed']}_{job['case']}.log"
            log_path.parent.mkdir(exist_ok=True)
            with log_path.open('a') as log:
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                          '--job-index', str(index)], cwd=ROOT,
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                status('running', job_index=index, job=job, child_pid=child.pid,
                       completed=aggregate(), planned=45, log=str(log_path))
                print(json.dumps(dict(event='started', index=index, job=job, log=str(log_path))), flush=True)
                code = child.wait()
            if code:
                raise RuntimeError(f'Job {index} failed with exit {code}; see {log_path}')
            if job['case'] == 'cfc_constant':
                cfg = json.loads((run / 'config.json').read_text())
                ref = json.loads((folder(job) / 'cfc_real/config.json').read_text())
                for key in ['full_initial_sha256', 'common_initial_sha256', 'splits_sha256',
                            'feature_control', 'parameter_count', 'pt_epochs', 'ft_epochs',
                            'pt_lr', 'pt_weight_decay', 'ft_mlp_lr', 'ft_temporal_lr', 'ft_weight_decay']:
                    assert cfg[key] == ref[key], key
            print(json.dumps(dict(event='completed', index=index, completed=aggregate())), flush=True)
        status('completed', completed=aggregate(), planned=45, elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-index', type=int, choices=range(45))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    try:
        main(args.job_index, args.prepare_only)
    except Exception as error:
        import traceback
        if args.job_index is None:
            status('failed', error=repr(error))
        traceback.print_exc()
        sys.exit(1)
