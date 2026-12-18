"""Six no-time CfC trainings to confirm the seed1 GJWiFi pilot."""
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import queue_gjwifi_gate_controls as base
from queue_gjwifi_capacity_control import read, save, sha
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib

OUT = ROOT / 'results/gjwifi/no_time_confirmation/e1_pilot_three_seeds'
SEED1 = base.OUT


def status(stage, **kw):
    save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **kw))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        return read(OUT / 'plan.json')
    assert read(SEED1 / 'queue_status.json')['stage'] == 'completed'
    cfg = read(ROOT / 'configs/gjwifi/e1_mlp_cfc_t04_loso_seed1_settings.json')
    checks = base.preflight(cfg)
    jobs = []
    refs = []
    for seed in [2, 3]:
        save(OUT / f'seed_{seed}/preflight.json', checks)
        for subject in base.SUBJECTS:
            c = dict(cfg)
            c.update(seeds=[seed], evaluate_test=False,
                     dataset_path=f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv',
                     results_dir=str(OUT / f'seed_{seed}/training/no_time/subject_{subject:02d}'))
            path = OUT / f'configs/seed_{seed}_subject_{subject:02d}.json'
            save(path, c)
            jobs.append(dict(seed=seed, subject=subject, config=str(path)))
    for seed in [1, 2, 3]:
        for mode in ['cfc128', 'lstm128', 'lstm63']:
            for subject in base.SUBJECTS:
                p = base.REFERENCE / f'evaluation/{mode}/seed_{seed}/subject_{subject:02d}.json'
                refs.append(dict(kind=mode, path=str(p), sha256=sha(p)))
    for subject in base.SUBJECTS:
        p = SEED1 / f'evaluation/no_time/subject_{subject:02d}.json'
        refs.append(dict(kind='no_time', path=str(p), sha256=sha(p)))
    files = [Path(__file__).resolve(), Path(base.__file__), ROOT / 'scripts/nfsfi_cfc_gate_ablation.py',
             ROOT / 'scripts/evaluate_gjwifi_packet_loss.py', ROOT / 'src/models/cfc.py',
             ROOT / 'src/experiments/runner.py', ROOT / 'src/experiments/gjwifi/run.py']
    plan = dict(jobs=jobs, new_trainings=6, subjects=base.SUBJECTS, training_seeds=[1, 2, 3],
                references=refs, preflight=checks,
                protocol='Fixed LR0.0015, AdamW weight_decay0, batch64, <=100epochs, early stopping15 by validation loss. H128/backbone32x2; remove time_a only. Native data, no loss augmentation. Same encoder and masked readout, original splits. No LR search.',
                evaluation='Clean +50percent iid/burst8, masks1..5, true elapsed gaps. Compare paired training seeds and persons; seed1 no-time reused, complete CfC/LSTM references reused.',
                limitations='Three chosen pilot persons; removing time_a changes parameter count34215->29991. No capacity or LR controls yet. Test set already explored. Seed repeats are not independent subject populations.',
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files})
    for subject in base.SUBJECTS:
        p = ROOT / f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv'
        plan['source_sha256'][str(p.relative_to(ROOT))] = sha(p)
    for p in files:
        dest = OUT / 'source_snapshot' / str(p.relative_to(ROOT)).replace('/', '__')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    save(OUT / 'plan.json', plan)
    return plan


def worker(seed, subject, config, evaluate_only=False):
    base.OUT = OUT / f'seed_{seed}'
    if evaluate_only:
        base.evaluate_subject('no_time', subject, seed=seed)
        return
    # Retained initial parameters are exactly equal for each new seed too.
    cfg = read(config)
    torch.manual_seed(seed)
    base.install('default')
    full = base.model_from_config(cfg).state_dict()
    torch.manual_seed(seed)
    base.install('no_time')
    reduced = base.model_from_config(cfg).state_dict()
    assert all(torch.equal(v, full[k]) for k, v in reduced.items())
    del full, reduced
    base.train('no_time', subject, config, seed=seed)


def aggregate():
    refs = []
    rows = []
    for ref in read(OUT / 'plan.json')['references']:
        assert sha(ref['path']) == ref['sha256']
        data = read(ref['path'])['results']
        data = [r for r in data if r['rate'] in [0., .5]]
        rows += data
        if ref['kind'] == 'cfc128':
            refs += data
    for seed in [2, 3]:
        for p in (OUT / f'seed_{seed}/evaluation/no_time').glob('subject_*.json'):
            for r in read(p)['results']:
                matches = [a for a in refs if all(a[k] == r[k] for k in ['training_seed', 'subject', 'loss_model', 'rate', 'mask_seed'])]
                assert len(matches) == 1
                assert matches[0]['test_samples'] == r['test_samples']
                assert np.isclose(matches[0]['remaining_fraction'], r['remaining_fraction'], atol=1e-12)
                rows.append(r)
    groups = []
    paired = []
    for mode in ['lstm128', 'lstm63', 'cfc128', 'no_time']:
        for loss in ['iid', 'burst']:
            for rate in [0., .5]:
                means = []
                for subject in base.SUBJECTS:
                    for seed in [1, 2, 3]:
                        a = [r for r in rows if (r['mode'], r['subject'], r['training_seed'], r['loss_model'], r['rate']) ==
                             (mode, subject, seed, loss, rate)]
                        if len(a) == (1 if rate == 0 else 5):
                            m = dict(mode=mode, subject=subject, training_seed=seed, loss_model=loss, rate=rate,
                                     **{k: float(np.mean([r[k] for r in a])) for k in ['accuracy', 'f1_macro']})
                            paired.append(m)
                            means.append(m)
                if len(means) == 9:
                    seed_means = [float(np.mean([m['f1_macro'] for m in means if m['training_seed'] == seed])) for seed in [1, 2, 3]]
                    groups.append(dict(mode=mode, loss_model=loss, rate=rate, subjects=3, training_seeds=3,
                                       **{k: float(np.mean([m[k] for m in means])) for k in ['accuracy', 'f1_macro']},
                                       f1_seed_mean_sample_std_pp=100*float(np.std(seed_means, ddof=1))))
    for g in groups:
        clean = next(a for a in groups if a['mode'] == g['mode'] and a['loss_model'] == g['loss_model'] and a['rate'] == 0)
        g['f1_change_vs_clean_pp'] = 100*(g['f1_macro']-clean['f1_macro'])
    save(OUT / 'results_summary.json', dict(groups=groups, paired_person_seed_means=paired, results=rows,
                                          completed_new_evaluations=len(list(OUT.glob('seed_*/evaluation/no_time/subject_*.json')))))
    base.evaluation._write_csv(OUT / 'results_summary.csv', groups)


def launch(job, evaluate_only=False):
    while free_gpu_mib() < 3072:
        status('waiting_for_gpu_memory', job=job)
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            return False
        time.sleep(15)
    if (OUT / 'STOP_AFTER_CURRENT').exists():
        return False
    assert shutil.disk_usage(ROOT).free > 1024**3
    label = f"{'evaluate' if evaluate_only else 'train'}_seed_{job['seed']}_subject_{job['subject']:02d}"
    log = OUT / (label + '.log')
    args = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(job['seed']), str(job['subject']), job['config']]
    if evaluate_only:
        args.append('--evaluate-only')
    with log.open('a') as stream:
        child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        status('running', job=job, phase='evaluation' if evaluate_only else 'training', child_pid=child.pid, log=str(log))
        print(json.dumps(dict(event='started', label=label)), flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f'Worker failed: {log}')
    print(json.dumps(dict(event='completed', label=label)), flush=True)
    return True


def main(prepare_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = prepare()
    if prepare_only:
        print(json.dumps(dict(new_trainings=6, preflight=plan['preflight']['no_time'])))
        return
    assert not (OUT / 'queue_status.json').exists(), 'Inspect queue before restart'
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest
    started = time.monotonic()
    for job in plan['jobs']:
        if not launch(job) or not launch(job, evaluate_only=True):
            status('stopped_between_jobs')
            return
        aggregate()
    assert read(OUT / 'results_summary.json')['completed_new_evaluations'] == 6
    status('completed', new_trainings=6, elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', nargs=3)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.worker:
            worker(int(args.worker[0]), int(args.worker[1]), args.worker[2], args.evaluate_only)
        else:
            main(args.prepare_only)
    except Exception as error:
        if not args.worker:
            status('failed', error=repr(error))
        raise
