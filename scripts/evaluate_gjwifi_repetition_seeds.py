"""Confirm the GJWiFi repetition diagnostic on existing training seeds2/3."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_gjwifi_update_order_controls as base
from queue_gjwifi_capacity_control import read, save, sha, find_summary
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib

OUT = ROOT / 'results/gjwifi/repetition_confirmation/e1_pilot_three_seeds'
SEED1 = base.OUT
CONTROLS = ['identity', 'repeat_split', 'repeat_zero']


def status(stage, **kw):
    save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **kw))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        return read(OUT / 'plan.json')
    assert read(SEED1 / 'queue_status.json')['stage'] == 'completed'
    checks = base.checks()
    source = [Path(__file__).resolve(), Path(base.__file__), ROOT / 'scripts/evaluate_gjwifi_packet_loss.py',
              ROOT / 'src/models/cfc.py', ROOT / 'src/models/lstm.py', ROOT / 'src/data/gjwifi/dataset.py']
    seed1_refs = []
    for subject in base.SUBJECTS:
        p = SEED1 / f'evaluation/subject_{subject:02d}.json'
        seed1_refs.append(dict(subject=subject, path=str(p), sha256=sha(p)))
    workers = []
    for seed in [2, 3]:
        refs = []
        for subject in base.SUBJECTS:
            for mode in base.MODES:
                model = 'cfc' if mode == 'cfc128' else 'lstm'
                p = find_summary(base.REFERENCE / f'final/{mode}/seed_{seed}/subject_{subject:02d}', model, seed)
                s = read(p)
                metrics = base.REFERENCE / f'evaluation/{mode}/seed_{seed}/subject_{subject:02d}.json'
                refs.append(dict(subject=subject, mode=mode, summary=str(p), summary_sha256=sha(p),
                                 checkpoint_sha256=sha(s['checkpoint_path']), reference_metrics=str(metrics),
                                 reference_metrics_sha256=sha(metrics)))
        save(OUT / f'seed_{seed}/plan.json', dict(references=refs, training_seed=seed,
                                                controls=CONTROLS, conditions=base.jobs()))
        workers += [dict(seed=seed, subject=s) for s in base.SUBJECTS]
    plan = dict(training_seeds=[1, 2, 3], new_evaluation_seeds=[2, 3], subjects=base.SUBJECTS,
                controls=CONTROLS, models=base.MODES, new_metric_rows=594, combined_metric_rows=891,
                workers=workers, seed1_references=seed1_refs, preflight=checks,
                protocol='Frozen checkpoints. Only repetition controls, no new shuffle or training. Same loss masks, transforms and timing as seed1; exact transform hashes and sample IDs/labels checked against seed1.',
                averaging='Masks within person/training seed; seeds within person; equal mean of three persons. Paired per-person/seed changes and seed-level spread also reported.',
                limitations='Exploratory three selected persons. Shared tests and overlapping fold training. Repetition changes recurrent updates AND aggregation. split repeats can place arriving amplitude earlier inside preceding gap; zero repeats use zero-time updates.',
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source})
    for subject in base.SUBJECTS:
        p = ROOT / f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv'
        plan['source_sha256'][str(p.relative_to(ROOT))] = sha(p)
    for p in source:
        dest = OUT / 'source_snapshot' / str(p.relative_to(ROOT)).replace('/', '__')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    save(OUT / 'plan.json', plan)
    return plan


def worker(seed, subject):
    base.OUT = OUT / f'seed_{seed}'
    base.CONTROLS = CONTROLS
    base.worker(subject, training_seed=seed)
    path = base.OUT / f'evaluation/subject_{subject:02d}.json'
    data = read(path)
    assert len(data['results']) == 99
    refs = read(SEED1 / f'evaluation/subject_{subject:02d}.json')['results']
    for r in data['results']:
        assert r['training_seed'] == seed
        matches = [a for a in refs if all(a[k] == r[k] for k in ['subject', 'mode', 'control', 'loss_model', 'rate', 'mask_seed'])]
        assert len(matches) == 1 and matches[0]['transform_sha256'] == r['transform_sha256']
        assert matches[0]['test_samples'] == r['test_samples']
    for condition in base.jobs():
        name = f"{condition['loss_model']}_{condition['rate']}_{condition['mask_seed']}.npz"
        old = SEED1 / f'predictions/subject_{subject:02d}' / name
        new = base.OUT / f'predictions/subject_{subject:02d}' / name
        with np.load(old) as a, np.load(new) as b:
            assert np.array_equal(a['labels'], b['labels'])
            assert np.array_equal(a['sample_ids'], b['sample_ids'])
    data['paired_seed1_checks'] = 'Transform hashes, sample IDs and labels identical'
    save(path, data)


def aggregate():
    rows = []
    for ref in read(OUT / 'plan.json')['seed1_references']:
        assert sha(ref['path']) == ref['sha256']
        rows += [r for r in read(ref['path'])['results'] if r['control'] in CONTROLS]
    for seed in [2, 3]:
        for p in (OUT / f'seed_{seed}/evaluation').glob('subject_*.json'):
            data = read(p)
            if 'paired_seed1_checks' in data:
                rows += data['results']
    paired = []
    for seed in [1, 2, 3]:
        for subject in base.SUBJECTS:
            for mode in base.MODES:
                for loss, rate in [('iid', 0.), ('iid', .5), ('burst', .5)]:
                    conditions = {}
                    for control in CONTROLS:
                        a = [r for r in rows if (r['training_seed'], r['subject'], r['mode'], r['control'], r['loss_model'], r['rate']) ==
                             (seed, subject, mode, control, loss, rate)]
                        if len(a) == (1 if rate == 0 else 5):
                            conditions[control] = {k: float(np.mean([r[k] for r in a])) for k in ['accuracy', 'f1_macro']}
                    if len(conditions) == 3:
                        for control, metrics in conditions.items():
                            paired.append(dict(training_seed=seed, subject=subject, mode=mode, control=control,
                                               loss_model=loss, rate=rate, **metrics,
                                               f1_change_vs_identity_pp=100*(metrics['f1_macro']-conditions['identity']['f1_macro'])))
    groups = []
    for mode in base.MODES:
        for control in CONTROLS:
            for loss, rate in [('iid', 0.), ('iid', .5), ('burst', .5)]:
                a = [r for r in paired if (r['mode'], r['control'], r['loss_model'], r['rate']) == (mode, control, loss, rate)]
                if len(a) != 9:
                    continue
                seed_means = [float(np.mean([r['f1_macro'] for r in a if r['training_seed'] == s])) for s in [1, 2, 3]]
                groups.append(dict(mode=mode, control=control, loss_model=loss, rate=rate, subjects=3, training_seeds=3,
                                   **{k: float(np.mean([r[k] for r in a])) for k in ['accuracy', 'f1_macro', 'f1_change_vs_identity_pp']},
                                   f1_seed_mean_sample_std_pp=100*float(np.std(seed_means, ddof=1)),
                                   positive_person_seed_changes=sum(r['f1_change_vs_identity_pp'] > 1e-10 for r in a)))
    save(OUT / 'results_summary.json', dict(completed_metric_rows=len(rows), planned_metric_rows=891,
                                          groups=groups, paired_person_seed_means=paired, results=rows))
    base.evaluation._write_csv(OUT / 'results_summary.csv', groups)
    base.evaluation._write_csv(OUT / 'paired_person_seed_means.csv', paired)


def main(prepare_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = prepare()
    if prepare_only:
        print(json.dumps(dict(new_metric_rows=594, preflight=plan['preflight'])))
        return
    assert not (OUT / 'queue_status.json').exists(), 'Inspect existing queue before restart'
    for p, digest in plan['source_sha256'].items():
        assert sha(ROOT / p) == digest
    for seed in [2, 3]:
        for ref in read(OUT / f'seed_{seed}/plan.json')['references']:
            assert sha(ref['summary']) == ref['summary_sha256']
            assert sha(read(ref['summary'])['checkpoint_path']) == ref['checkpoint_sha256']
            assert sha(ref['reference_metrics']) == ref['reference_metrics_sha256']
    started = time.monotonic()
    for job in plan['workers']:
        while free_gpu_mib() < 2048:
            status('waiting_for_gpu_memory', job=job)
            if (OUT / 'STOP_AFTER_CURRENT').exists():
                status('stopped_between_jobs')
                return
            time.sleep(15)
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            status('stopped_between_jobs')
            return
        assert shutil.disk_usage(ROOT).free > 1024**3
        log = OUT / f"seed_{job['seed']}_subject_{job['subject']:02d}.log"
        with log.open('a') as stream:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                                     str(job['seed']), str(job['subject'])], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status('running', job=job, child_pid=child.pid, log=str(log))
            print(json.dumps(dict(event='started', **job)), flush=True)
            code = child.wait()
        if code:
            raise RuntimeError(f'Worker failed: {log}')
        aggregate()
        print(json.dumps(dict(event='completed', **job)), flush=True)
    assert read(OUT / 'results_summary.json')['completed_metric_rows'] == 891
    status('completed', new_metric_rows=594, combined_metric_rows=891, elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', nargs=2, type=int)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(*args.worker)
        else:
            main(args.prepare_only)
    except Exception as error:
        if not args.worker:
            status('failed', error=repr(error))
        raise
