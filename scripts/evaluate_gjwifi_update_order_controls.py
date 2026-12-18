"""Frozen seed-1 GJWiFi models: update-count and local-order diagnostics."""
from __future__ import annotations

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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_gjwifi_packet_loss as evaluation
from queue_gjwifi_capacity_control import read, save, sha, find_summary
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib
from src.data.gjwifi.dataset import collate_gjwifi_samples
from src.training.metrics import macro_f1_score

OUT = ROOT / 'results/gjwifi/update_order_controls/e1_pilot_seed1'
REFERENCE = ROOT / 'results/gjwifi/capacity_control/e1_pilot_three_seeds'
SUBJECTS = [3, 4, 10]
MODES = ['lstm128', 'lstm63', 'cfc128']
CONTROLS = ['identity', 'repeat_split', 'repeat_zero', 'shuffle8', 'shuffle32']


def transform(sample, control, original_count):
    result = dict(sample)
    n = int(sample['length'])
    x, dt = sample['signals'], sample['delta_times']
    index = torch.arange(n)
    if control.startswith('shuffle'):
        size = int(control.removeprefix('shuffle'))
        digest = hashlib.sha256(f"{sample['sample_id']}|block{size}|seed101".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
        # Endpoints stay fixed; only amplitudes move, time grid stays native.
        for start in range(1, n - 1, size):
            stop = min(start + size, n - 1)
            index[start:stop] = torch.from_numpy(rng.permutation(np.arange(start, stop)))
        result['signals'] = x[index]
    elif control.startswith('repeat'):
        target = original_count if original_count > n else 2 * n
        edges = torch.div(torch.arange(n + 1) * target, n, rounding_mode='floor')
        counts = edges[1:] - edges[:-1]
        assert torch.all(counts >= 1)
        index = torch.repeat_interleave(torch.arange(n), counts)
        result['signals'] = x[index]
        if control == 'repeat_split':
            new_dt = torch.repeat_interleave(dt / counts, counts)
        else:
            assert control == 'repeat_zero'
            new_dt = torch.zeros(target, dtype=dt.dtype)
            new_dt[edges[:-1]] = dt
        result['delta_times'] = new_dt
        result['times'] = new_dt.cumsum(0)
        result['length'] = torch.tensor(target, dtype=torch.long)
    else:
        assert control == 'identity'
    return result, index


def checks():
    for n in [2, 3, 9, 37]:
        sample = dict(signals=torch.arange(n * 3, dtype=torch.float32).reshape(n, 3),
                      delta_times=torch.cat([torch.zeros(1), torch.linspace(.001, .04, n - 1)]),
                      length=torch.tensor(n), sample_id='probe')
        sample['times'] = sample['delta_times'].cumsum(0)
        for original in [n, 2 * n + 1]:
            for control in CONTROLS:
                r, index = transform(sample, control, original)
                assert torch.equal(r['signals'], sample['signals'][index])
                assert int(index[0]) == 0 and int(index[-1]) == n - 1
                assert r['delta_times'][0] == 0 and torch.all(r['delta_times'] >= 0)
                assert torch.isclose(r['delta_times'].sum(), sample['delta_times'].sum(), atol=1e-6)
                if control.startswith('repeat'):
                    assert len(index) == (original if original > n else 2 * n)
                    assert torch.equal(torch.unique_consecutive(index), torch.arange(n))
                    counts = torch.bincount(index, minlength=n)
                    ends = counts.cumsum(0) - 1
                    firsts = counts.cumsum(0) - counts
                    anchor = ends if control == 'repeat_split' else firsts
                    assert torch.allclose(r['times'][anchor], sample['times'], atol=1e-6)
                else:
                    assert torch.equal(index.sort().values, torch.arange(n))
                    assert torch.equal(r['delta_times'], sample['delta_times'])
                    assert torch.equal(index, transform(sample, control, original)[1])
    return 'Repetition counts, value identity/order, duration/arrival anchors, fixed endpoints, permutations and deterministic seeds passed'


def jobs():
    return [dict(loss_model=loss, rate=rate, mask_seed=seed)
            for loss in ['iid', 'burst'] for rate in [0., .5]
            for seed in ([0] if rate == 0 else [1, 2, 3, 4, 5])
            if not (loss == 'burst' and rate == 0)]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        return read(OUT / 'plan.json')
    refs = []
    for subject in SUBJECTS:
        for mode in MODES:
            model = 'cfc' if mode == 'cfc128' else 'lstm'
            p = find_summary(REFERENCE / f'search/{mode}/factor_1p0/subject_{subject:02d}', model, 1)
            s = read(p)
            metrics = REFERENCE / f'evaluation/{mode}/seed_1/subject_{subject:02d}.json'
            refs.append(dict(subject=subject, mode=mode, summary=str(p), summary_sha256=sha(p),
                             checkpoint_sha256=sha(s['checkpoint_path']),
                             reference_metrics=str(metrics), reference_metrics_sha256=sha(metrics)))
    files = [Path(__file__).resolve(), ROOT / 'scripts/evaluate_gjwifi_packet_loss.py',
             ROOT / 'src/data/gjwifi/dataset.py', ROOT / 'src/models/cfc.py', ROOT / 'src/models/lstm.py']
    plan = dict(subjects=SUBJECTS, training_seed=1, models=MODES, controls=CONTROLS,
                conditions=jobs(), expected_metric_rows=495, permutation_seed=101,
                references=refs, preflight=checks(),
                protocol='Frozen weights. Loss masks1..5, 50percent iid/burst8, native timing. Shared transformed batches across models; first/last values fixed. Repeat to original count after loss, double count on clean data. Original checkpoints, no optimization.',
                limitations='One permutation per sample/block size, one training seed, three selected persons. Repeat_split places copies of the arriving amplitude earlier inside its preceding gap; an acausal diagnostic, not recovered measurements. Repeat_zero adds zero-time updates at existing arrival times. Neither is interpolation of missing measured values. Shuffling amplitudes fixes timestamps but changes their association; blocks count packets, not seconds.',
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files})
    for subject in SUBJECTS:
        p = ROOT / f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv'
        plan['source_sha256'][str(p.relative_to(ROOT))] = sha(p)
    for p in files:
        dest = OUT / 'source_snapshot' / str(p.relative_to(ROOT)).replace('/', '__')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    save(OUT / 'plan.json', plan)
    return plan


def status(stage, **kw):
    save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **kw))


@torch.no_grad()
def worker(subject, training_seed=1):
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    plan = read(OUT / 'plan.json')
    refs = {r['mode']: r for r in plan['references'] if r['subject'] == subject}
    summaries = {m: read(r['summary']) for m, r in refs.items()}
    models = {m: evaluation._build_model(s, torch.device('cuda')) for m, s in summaries.items()}
    for s in summaries.values():
        assert s['dataset_path'] == summaries['cfc128']['dataset_path']
    rows = []
    for condition in jobs():
        loader, total, remaining = evaluation._test_loader(summaries['cfc128'], rate=condition['rate'],
                    loss_seed=condition['mask_seed'], loss_model=condition['loss_model'], time_mode='preserve')
        dataset = loader.dataset.dataset
        original = {r['window_id']: int(r['frame_count']) for r in dataset.rows}
        all_labels, ids = [], []
        predictions = {(c, m): [] for c in CONTROLS for m in MODES}
        hashes = {c: hashlib.sha256() for c in CONTROLS}
        for batch in loader:
            all_labels.append(batch['label'])
            ids += batch['sample_id']
            for control in CONTROLS:
                samples = []
                for i, sample_id in enumerate(batch['sample_id']):
                    n = int(batch['length'][i])
                    sample = {k: batch[k][i, :n].clone() for k in ['signals', 'delta_times', 'times']}
                    sample.update({k: batch[k][i] for k in ['length', 'label', 'subject', 'environment', 'condition', 'sample_id', 'split']})
                    changed, index = transform(sample, control, original[sample_id])
                    hashes[control].update(sample_id.encode())
                    hashes[control].update(index.numpy().tobytes())
                    hashes[control].update(changed['delta_times'].numpy().tobytes())
                    samples.append(changed)
                altered = collate_gjwifi_samples(samples)
                x = altered['signals'].cuda()
                dt = altered['delta_times'].cuda()
                lengths = altered['length'].cuda()
                for mode, model in models.items():
                    pred = model(x, dt, lengths).argmax(1).cpu()
                    predictions[(control, mode)].append(pred)
        labels = torch.cat(all_labels)
        assert len(labels) == total and len(set(ids)) == total
        for control in CONTROLS:
            for mode in MODES:
                pred = torch.cat(predictions[(control, mode)])
                acc = float((pred == labels).float().mean())
                f1 = macro_f1_score(labels, pred, 6)
                if control == 'identity':
                    reference = [r for r in read(refs[mode]['reference_metrics'])['results'] if
                                 all(r[k] == condition[k] for k in ['loss_model', 'rate', 'mask_seed'])]
                    assert len(reference) == 1
                    assert abs(reference[0]['accuracy'] - acc) < 1e-7
                    assert abs(reference[0]['f1_macro'] - f1) < 1e-8
                rows.append(dict(subject=subject, training_seed=training_seed, mode=mode, control=control,
                                 **condition, accuracy=acc, f1_macro=f1, test_samples=total,
                                 remaining_fraction=remaining, transform_sha256=hashes[control].hexdigest()))
        target = OUT / f'predictions/subject_{subject:02d}'
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{condition['loss_model']}_{condition['rate']}_{condition['mask_seed']}.npz"
        np.savez_compressed(path, labels=labels.numpy(), sample_ids=np.asarray(ids),
                            **{f'{c}__{m}': torch.cat(p).numpy() for (c, m), p in predictions.items()})
        save(OUT / f'evaluation/subject_{subject:02d}.json', dict(results=rows))
        print(json.dumps(dict(event='condition_completed', subject=subject, **condition, metric_rows=len(rows))), flush=True)


def aggregate():
    rows = []
    for p in (OUT / 'evaluation').glob('subject_*.json'):
        rows += read(p)['results']
    groups = []
    for mode in MODES:
        for control in CONTROLS:
            for loss, rate in [('iid', 0.), ('iid', .5), ('burst', .5)]:
                persons = []
                for subject in SUBJECTS:
                    a = [r for r in rows if (r['subject'], r['mode'], r['control'], r['loss_model'], r['rate']) ==
                         (subject, mode, control, loss, rate)]
                    if len(a) == (1 if rate == 0 else 5):
                        persons.append({k: float(np.mean([r[k] for r in a])) for k in ['accuracy', 'f1_macro']})
                if len(persons) == 3:
                    groups.append(dict(mode=mode, control=control, loss_model=loss, rate=rate, subjects=3,
                                       **{k: float(np.mean([r[k] for r in persons])) for k in ['accuracy', 'f1_macro']}))
    for r in groups:
        identity = next(a for a in groups if (a['mode'], a['control'], a['loss_model'], a['rate']) ==
                        (r['mode'], 'identity', r['loss_model'], r['rate']))
        r['f1_change_vs_identity_pp'] = 100 * (r['f1_macro'] - identity['f1_macro'])
    save(OUT / 'results_summary.json', dict(completed_metric_rows=len(rows), planned_metric_rows=495,
         groups=groups, results=rows, averaging='Mean over masks within person; equal mean over persons; seed1 only.'))
    evaluation._write_csv(OUT / 'results_summary.csv', groups)


def main(prepare_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = prepare()
    if prepare_only:
        print(json.dumps(dict(preflight=plan['preflight'], metric_rows=495)))
        return
    assert not (OUT / 'queue_status.json').exists(), 'Inspect queue before restart'
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest
    for ref in plan['references']:
        assert sha(ref['summary']) == ref['summary_sha256']
        assert sha(read(ref['summary'])['checkpoint_path']) == ref['checkpoint_sha256']
        assert sha(ref['reference_metrics']) == ref['reference_metrics_sha256']
    started = time.monotonic()
    for subject in SUBJECTS:
        while free_gpu_mib() < 2048:
            status('waiting_for_gpu_memory', subject=subject)
            if (OUT / 'STOP_AFTER_CURRENT').exists():
                status('stopped_between_jobs')
                return
            time.sleep(15)
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            status('stopped_between_jobs')
            return
        assert shutil.disk_usage(ROOT).free > 1024 ** 3
        log = OUT / f'subject_{subject:02d}.log'
        with log.open('a') as stream:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(subject)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            status('running', subject=subject, child_pid=child.pid, log=str(log))
            print(json.dumps(dict(event='started', subject=subject)), flush=True)
            code = child.wait()
        if code:
            raise RuntimeError(f'Subject{subject} failed: {log}')
        aggregate()
        print(json.dumps(dict(event='completed', subject=subject)), flush=True)
    assert read(OUT / 'results_summary.json')['completed_metric_rows'] == 495
    status('completed', elapsed_seconds=time.monotonic()-started, metric_rows=495)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', type=int)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(args.worker)
        else:
            main(args.prepare_only)
    except Exception as error:
        if not args.worker:
            status('failed', error=repr(error))
        raise
