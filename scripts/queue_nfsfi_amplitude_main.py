"""Normal-amplitude comparison: matched GRU/CfC, then constant-time CfC."""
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
import run_nfsfi_validation_comparison as base

ROOT = base.ROOT
OUT = ROOT / 'results/nfs_fi/normal_amplitude_five_targets'
FACTORS = [.3, 1., 3.]
DECAYS = [.001, .01]
ARCH = {'gru98': ('gru', 98, 'no_embedding'),
        'cfc_real': ('cfc', 64, 'no_embedding'),
        'cfc_constant': ('cfc', 64, 'no_embedding_constant')}
STAGES = [('main', ['gru98', 'cfc_real']), ('constant_control', ['cfc_constant'])]
PLANNED_TRAININGS = 120
EXPECTED_PARAMETERS = dict(gru98=76130, cfc_real=76362, cfc_constant=76362)
WORKER_SCRIPT = Path(__file__).resolve()
EXTRA_SOURCES = []
MIN_FREE_MIB = 3072


def read(path):
    return json.loads(Path(path).read_text())


def split(target):
    return ROOT / f'results/nfs_fi/overnight_mean_time/target_{target:02d}/splits.json'


def status(stage, **kw):
    base.save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **kw))


def folder(job):
    root = OUT / f"target_{job['target']:02d}"
    if job['task'] == 'search':
        return root / 'search' / (job['mode'] + f"_lr{job['factor']:g}_wd{job['decay']:g}")
    return root / f"final/seed_{job['seed']}" / job['mode']


def search_jobs(modes):
    return [dict(task='search', target=t, mode=m, factor=f, decay=d, seed=10)
            for t in range(1, 6) for m in modes for f in FACTORS for d in DECAYS]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT / 'scripts/run_nfsfi_validation_comparison.py'] + EXTRA_SOURCES
    protocol = dict(targets=list(range(1, 6)), seeds=[10, 11, 12], training_runs=PLANNED_TRAININGS,
        stages=[list(s) for s in STAGES], candidates_per_model_target=6, learning_rate_factors=FACTORS,
        pretraining_weight_decay=DECAYS,
        base_learning_rates=dict(gru_pt=.001, cfc_pt=.0001, ft_mlp=.003, ft_temporal=.0009),
        learning_rate_rule='Multiply all three learning rates by candidate factor. Same grid size, model-specific PT base.',
        fixed=dict(pt_epochs=50, ft_epochs=200, ft_weight_decay=.001, readout='mean',
                   features='117 published amplitude features, no extra zscore, differences, time embedding or packet-loss augmentation'),
        selection='Seed10: minimum target validation loss, ties factor then PT weight decay. PT checkpoint by source validation loss. Lock every target/model choice in each stage before any test evaluation in that stage.',
        repeats='Seeds11/12 repeat selected hyperparameters. Seed10 selected checkpoint evaluated without retraining.',
        reuse='Fresh validation-only searches; no existing test results used for candidate selection.',
        limitations='Previously inspected exploratory test splits. Equal candidates and epochs, not equal wall time. Domain-level published amplitude scaling predates splits. Repeated seeds share test recordings; target training folds overlap.',
        gpu_resources=dict(min_free_mib=MIN_FREE_MIB, memory_fraction=base.GPU_MEMORY_FRACTION),
        parameters={}, sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources + [split(t) for t in range(1, 6)]})
    for mode, (kind, hidden, _) in ARCH.items():
        model = base.Model(kind, readout='mean', input_size=117, gru_hidden_size=hidden)
        protocol['parameters'][mode] = sum(p.numel() for p in model.parameters())
    assert protocol['parameters'] == EXPECTED_PARAMETERS
    if any(a[0] in ('cfc_autoncp', 'ltc') for a in ARCH.values()):
        from nfsfi_liquid_models import parameter_audit
        protocol['liquid_models'] = {}
        for mode, (kind, hidden, _) in ARCH.items():
            model = base.Model(kind, readout='mean', input_size=117, gru_hidden_size=hidden)
            protocol['liquid_models'][mode] = dict(configuration=model.liquid_configuration,
                                                  parameter_audit=parameter_audit(model, kind))
        protocol['capacity_note'] = 'Original liquid architectures retained; registered parameter counts include fixed masks. Not parameter-matched to GRU98/dense CfC.'
    path = OUT / 'protocol.json'
    if path.exists():
        assert read(path) == protocol, 'Protocol or source changed'
    else:
        base.save(path, protocol)
        snapshot = OUT / 'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for p in sources:
            shutil.copy2(p, snapshot / p.name)
    for t in range(1, 6):
        for seed in [10, 11, 12]:
            # Only an initialization reference, not a trained GRU64 baseline.
            torch.manual_seed(seed)
            model = base.Model('gru', readout='mean', input_size=117)
            h = hashlib.sha256()
            for name, value in model.state_dict().items():
                if '.gru.' not in name:
                    h.update(name.encode()); h.update(value.numpy().tobytes())
            serialized = json.dumps(read(split(t)), indent=2, allow_nan=False)
            base.save(OUT / f'initialization/target_{t:02d}_seed_{seed}.json',
                      dict(common_initial_sha256=h.hexdigest(),
                           splits_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
                           note='Untrained GRU64 outer-layer initialization reference'))


def train(job):
    path = folder(job)
    base.OUT = path.parent
    kind, hidden, timing = ARCH[job['mode']]
    base.run(kind, readout='mean', run_name=path.name, seed=job['seed'],
        pt_lr=(.001 if kind == 'gru' else .0001) * job['factor'],
        pt_weight_decay=job['decay'], ft_mlp_lr=.003 * job['factor'],
        ft_temporal_lr=.0009 * job['factor'], evaluate_test=False,
        splits_override=split(job['target']), time_mode=timing, feature_mode='amplitude',
        gru_hidden_size=hidden,
        baseline_config=OUT / f"initialization/target_{job['target']:02d}_seed_{job['seed']}.json")


def select(stage, modes):
    choices = {}
    for t in range(1, 6):
        for mode in modes:
            jobs = [j for j in search_jobs(modes) if j['target'] == t and j['mode'] == mode]
            rows = []
            for job in jobs:
                path = folder(job)
                result = read(path / 'validation_results.json')
                assert result['test_evaluated'] is False
                assert not (path / 'test_predictions.npz').exists()
                cfg = read(path / 'config.json')
                rows.append(dict(job=job, validation=result, config=cfg))
            for row in rows[1:]:
                for key in ['full_initial_sha256', 'splits_sha256', 'feature_control']:
                    assert row['config'][key] == rows[0]['config'][key]
            best = min(rows, key=lambda r: (r['validation']['best_finetuning']['val_loss'],
                                           r['job']['factor'], r['job']['decay']))
            choices[f'{t}/{mode}'] = best
    base.save(OUT / f'{stage}_selection.json', dict(locked_before_test=True, selected=choices))
    return choices


def evaluate(job):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    locked = read(OUT / f"{job['stage']}_selection.json")
    assert locked['locked_before_test']
    path = Path(job['path'])
    cfg = read(path / 'config.json')
    assert not (path / 'results.json').exists()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(base.GPU_MEMORY_FRACTION, device=0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    base.OUT = path.parent
    bundle = base.load_bundle()
    splits = read(split(job['target']))
    timing = base.time_control(bundle, splits, ARCH[job['mode']][2])
    bundle, features = base.feature_control(bundle, 'amplitude')
    assert timing == cfg['timing_control'] and features == cfg['feature_control']
    kind, hidden, _ = ARCH[job['mode']]
    model = base.Model(kind, readout='mean', input_size=117, gru_hidden_size=hidden).cuda()
    checkpoint = torch.load(path / 'best_finetuning.pt', map_location='cuda')
    model.load_state_dict(checkpoint['state']); model.eval()
    loader = base.DataLoader(base.Samples(splits['target_test'], bundle), batch_size=64,
                             shuffle=False, num_workers=0)
    truth, probabilities = [], []
    with torch.no_grad():
        for batch in loader:
            x, dt, lengths, y = [v.cuda() for v in batch]
            logits = model(x, dt, lengths)
            assert torch.isfinite(logits).all()
            truth.append(y.cpu().numpy()); probabilities.append(logits.softmax(1).cpu().numpy())
    truth = np.concatenate(truth); probabilities = np.concatenate(probabilities)
    pred = probabilities.argmax(1)
    np.testing.assert_array_equal(truth, [r['label'] for r in splits['target_test']])
    np.savez_compressed(path / 'test_predictions.npz', y_true=truth, y_pred=pred,
        probabilities=probabilities, sample_ids=np.array([r['id'] for r in splits['target_test']]))
    base.save(path / 'results.json', dict(test_accuracy=float(accuracy_score(truth, pred)),
        test_macro_f1=float(f1_score(truth, pred, average='macro')),
        confusion_counts=confusion_matrix(truth, pred, labels=np.arange(10)).tolist(),
        test_samples=len(truth), completed_pt_epochs=50, completed_ft_epochs=200,
        best_ft_epoch=checkpoint['epoch'], selection_file=str(OUT / f"{job['stage']}_selection.json")))


def launch(job, completed, started):
    while True:
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs', completed_trainings=completed); return False
        if shutil.disk_usage(ROOT).free < 1024**3:
            raise RuntimeError('Less than 1 GiB disk reserve')
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                   '--format=csv,noheader,nounits'], text=True).splitlines()[0])
        if free >= MIN_FREE_MIB:
            break
        status('waiting_for_gpu_memory', free_mib=free, job=job, completed_trainings=completed)
        time.sleep(15)
    label = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:12]
    jobfile = OUT / 'jobs' / f'{label}.json'
    base.save(jobfile, job)
    logpath = jobfile.with_suffix('.log')
    with logpath.open('a') as log:
        child = subprocess.Popen([sys.executable, '-u', str(WORKER_SCRIPT),
                                  '--worker', str(jobfile)], cwd=ROOT, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT)
        status('running', job=job, child_pid=child.pid, log=str(logpath),
               completed_trainings=completed, planned_trainings=PLANNED_TRAININGS,
               elapsed_seconds=time.monotonic()-started)
        print(json.dumps(dict(event='started', job=job, log=str(logpath))), flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f'Worker exit {code}: {logpath}')
    print(json.dumps(dict(event='completed', job=job)), flush=True)
    return True


def main(prepare_only):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare()
    if prepare_only:
        return
    if (OUT / 'queue_status.json').exists():
        raise RuntimeError('Existing queue status; inspect before restart')
    started = time.monotonic(); completed = 0; all_results = []
    for stage, modes in STAGES:
        for job in search_jobs(modes):
            if not launch(job, completed, started): return
            completed += 1
        selected = select(stage, modes)
        for seed in [10, 11, 12]:
            for chosen in selected.values():
                job = dict(chosen['job'])
                if seed != 10:
                    job.update(task='repeat', seed=seed)
                    if not launch(job, completed, started): return
                    completed += 1
                ev = dict(task='evaluate', stage=stage, target=job['target'],
                          mode=job['mode'], seed=seed, path=str(folder(job)))
                if not launch(ev, completed, started): return
                all_results.append(dict(**ev, result=read(folder(job) / 'results.json')))
                base.save(OUT / 'summary.json', dict(results=all_results,
                    completed_trainings=completed, planned_trainings=PLANNED_TRAININGS))
    status('completed', completed_trainings=completed, elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker')
    args = parser.parse_args()
    try:
        if args.worker:
            job = read(args.worker)
            evaluate(job) if job['task'] == 'evaluate' else train(job)
        else:
            main(args.prepare_only)
    except Exception as error:
        if not args.worker:
            status('failed', error=repr(error))
        raise
