"""Nine seed-1 GJWiFi component controls, followed by paired loss evaluation."""
from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_gjwifi_packet_loss as evaluation
from nfsfi_cfc_gate_ablation import AblatedCfCCell
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib
from queue_gjwifi_capacity_control import read, save, sha, find_summary
from src.experiments.ehunam.run import build_ehunam_model
from src.training.evaluate import evaluate
import src.models.cfc as cfc_module

OUT = ROOT / 'results/gjwifi/gate_controls/e1_pilot_seed1'
REFERENCE = ROOT / 'results/gjwifi/capacity_control/e1_pilot_three_seeds'
SUBJECTS = [3, 4, 10]
MODES = ['no_time', 'fixed_half', 'single']
MASK_SEEDS = [1, 2, 3, 4, 5]
ORIGINAL_CELL = cfc_module.CfCCell


def install(mode):
    # Process-local cell substitution; project source and other jobs stay untouched.
    cfc_module.CfCCell = (ORIGINAL_CELL if mode == 'default' else
                         functools.partial(AblatedCfCCell, gate_ablation=mode))


def status(stage, **kw):
    save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **kw))


def folder(mode, subject):
    return OUT / f'training/{mode}/subject_{subject:02d}'


def model_from_config(cfg):
    keys = ['encoder_name', 'encoder_output_size', 'encoder_hidden_size',
            'encoder_dropout', 'encoder_activation', 'encoder_num_layers',
            'model_name', 'hidden_size', 'num_layers', 'activation',
            'cfc_backbone_units', 'cfc_backbone_layers', 'lstm_aggregation',
            'lstm_classifier_hidden_size', 'lstm_classifier_dropout']
    return build_ehunam_model(input_size=90, num_classes=6,
                              wiring_sparsity_level=.2, ode_unfolds=6,
                              cnn_channels=32, cnn_kernel_size=3,
                              **{k: cfg[k] for k in keys})


def preflight(cfg):
    torch.set_num_threads(2)
    torch.manual_seed(1)
    install('default')
    full = model_from_config(cfg).eval()
    base_state = full.state_dict()
    assert sum(p.numel() for p in full.parameters()) == 34215
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(2, 7, 90, generator=generator)
    dt = torch.rand(2, 7, generator=generator) * .02
    lengths = torch.tensor([7, 4])
    report = {}
    for mode in MODES:
        torch.manual_seed(1)
        install(mode)
        model = model_from_config(cfg).eval()
        state = model.state_dict()
        assert all(torch.equal(v, base_state[k]) for k, v in state.items())
        assert not any('time_a' in k for k in state)
        if mode != 'no_time':
            assert not any('time_b' in k for k in state)
        if mode == 'single':
            assert not any('.ff2.' in k for k in state)
        output = model(x, dt, lengths)
        assert torch.isfinite(output).all()
        assert torch.equal(output, model(x, dt * 100, lengths))
        altered = x.clone()
        altered[1, 4:] = 1000
        assert torch.equal(output, model(altered, dt, lengths))
        padded_x = torch.cat([x, torch.zeros(2, 3, 90)], 1)
        padded_dt = torch.cat([dt, torch.zeros(2, 3)], 1)
        assert torch.allclose(output, model(padded_x, padded_dt, lengths), atol=1e-6)
        cell = next(m for m in model.modules() if isinstance(m, AblatedCfCCell))
        inp = torch.randn(2, cell.input_size, generator=generator)
        hx = torch.randn(2, cell.hidden_size, generator=generator)
        z = cell.backbone(torch.cat([inp, hx], 1))
        f1 = cell.tanh(cell.ff1(z))
        expected = f1
        if mode != 'single':
            f2 = cell.tanh(cell.ff2(z))
            gate = cell.sigmoid(cell.time_b(z)) if mode == 'no_time' else .5
            expected = (1 - gate) * f1 + gate * f2
        assert torch.equal(cell(inp, hx, dt[:, :1])[0], expected)
        model.zero_grad()
        output.square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
        report[mode] = dict(parameters=sum(p.numel() for p in model.parameters()),
                            common_initial_parameters_identical=True,
                            formulas_time_independence_padding_and_gradients='passed')
    install('default')
    return report


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        return read(OUT / 'plan.json')
    assert read(REFERENCE / 'queue_status.json')['stage'] == 'completed'
    cfg = read(ROOT / 'configs/gjwifi/e1_mlp_cfc_t04_loso_seed1_settings.json')
    checks = preflight(cfg)
    jobs = []
    references = []
    for mode in MODES:
        for subject in SUBJECTS:
            config = dict(cfg)
            config.update(evaluate_test=False, seeds=[1], learning_rate=.0015,
                          dataset_path=f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv',
                          results_dir=str(folder(mode, subject)))
            path = OUT / f'configs/{mode}_subject_{subject:02d}.json'
            save(path, config)
            jobs.append(dict(mode=mode, subject=subject, seed=1, config=str(path)))
    for mode in ['lstm128', 'lstm63', 'cfc128']:
        assert read(REFERENCE / 'selection.json')['selected'][mode]['factor'] == 1
        for subject in SUBJECTS:
            p = REFERENCE / f'evaluation/{mode}/seed_1/subject_{subject:02d}.json'
            data = read(p)
            references.append(dict(mode=mode, subject=subject, path=str(p), sha256=sha(p),
                                   checkpoint_sha256=sha(data['source_checkpoint'])))
    files = [Path(__file__).resolve(), ROOT / 'scripts/nfsfi_cfc_gate_ablation.py',
             ROOT / 'scripts/evaluate_gjwifi_packet_loss.py',
             ROOT / 'scripts/queue_gjwifi_capacity_control.py',
             ROOT / 'src/models/cfc.py', ROOT / 'src/experiments/runner.py',
             ROOT / 'src/experiments/gjwifi/run.py', ROOT / 'src/experiments/ehunam/run.py',
             ROOT / 'src/data/gjwifi/dataset.py']
    plan = dict(subjects=SUBJECTS, training_seed=1, jobs=jobs, new_trainings=9,
                preflight=checks, references=references,
                learning_rate=.0015, weight_decay=0, epochs=100, early_stopping_patience=15,
                configuration='Original encoder90->64->32, dense CfC H128 backbone32x2, original masked last/attention/max/attention-std readout. Remove heads only; preserve common initialization. No training loss augmentation; no LR search.',
                evaluation=dict(rates=[0, .5], loss_models=['iid', 'burst'],
                                burst_length=8, mask_seeds=MASK_SEEDS, time_mode='preserve'),
                limitations='Exploratory one-seed pilot on persons3/4/10. Removed heads reduce parameter count; not a capacity-matched causal isolation. Fixed LR may suit variants differently. Compare loss degradation against each own clean baseline.',
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files})
    for subject in SUBJECTS:
        p = ROOT / f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv'
        plan['source_sha256'][str(p.relative_to(ROOT))] = sha(p)
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for p in files:
        shutil.copy2(p, snapshot / str(p.relative_to(ROOT)).replace('/', '__'))
    save(OUT / 'plan.json', plan)
    save(OUT / 'preflight.json', checks)
    return plan


def train(mode, subject, config, seed=1):
    install(mode)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.28)
    sys.argv = ['gjwifi.run', config]
    runpy.run_module('src.experiments.gjwifi.run', run_name='__main__')
    path = find_summary(folder(mode, subject), 'cfc', seed)
    summary = read(path)
    weights = torch.load(summary['checkpoint_path'], map_location='cpu', weights_only=True)
    assert not any('time_a' in k for k in weights)
    if mode != 'no_time':
        assert not any('time_b' in k for k in weights)
    if mode == 'single':
        assert not any('.ff2.' in k for k in weights)
    assert summary.get('test_f1_macro') is None
    summary['cfc_gate_ablation'] = mode
    summary['ablation_parameter_count'] = read(OUT / 'preflight.json')[mode]['parameters']
    save(path, summary)


def evaluate_subject(mode, subject, seed=1):
    install(mode)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    summary = read(find_summary(folder(mode, subject), 'cfc', seed))
    assert summary['cfc_gate_ablation'] == mode
    model = evaluation._build_model(summary, torch.device('cuda'))
    assert sum(p.numel() for p in model.parameters()) == summary['ablation_parameter_count']
    reference_folder = (REFERENCE / f'search/cfc128/factor_1p0/subject_{subject:02d}' if seed == 1 else
                        REFERENCE / f'final/cfc128/seed_{seed}/subject_{subject:02d}')
    reference_summary = read(find_summary(reference_folder, 'cfc', seed))
    for key in ['dataset_path', 'learning_rate', 'hidden_size', 'epochs', 'batch_size',
                'early_stopping_patience', 'weight_decay', 'lstm_aggregation']:
        assert summary[key] == reference_summary[key], key
    results = []
    for loss in ['iid', 'burst']:
        for rate in [0., .5]:
            for mask in ([0] if rate == 0 else MASK_SEEDS):
                loader, n, remaining = evaluation._test_loader(
                    summary, rate=rate, loss_seed=mask, loss_model=loss, time_mode='preserve')
                metrics = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device('cuda'))
                results.append(dict(mode=mode, training_seed=seed, subject=subject,
                                    loss_model=loss, rate=rate, mask_seed=mask,
                                    test_samples=n, remaining_fraction=remaining, **metrics))
    save(OUT / f'evaluation/{mode}/subject_{subject:02d}.json',
         dict(source_checkpoint=summary['checkpoint_path'], results=results))


def aggregate():
    plan = read(OUT / 'plan.json')
    refs = []
    for ref in plan['references']:
        assert sha(ref['path']) == ref['sha256']
        refs += [r for r in read(ref['path'])['results'] if r['rate'] in [0., .5]]
    rows = list(refs)
    for p in (OUT / 'evaluation').glob('*/subject_*.json'):
        rows += read(p)['results']
    # Matching mask IDs, sample counts and retained fractions against the old CfC.
    for r in rows:
        if r['mode'] not in MODES:
            continue
        match = [a for a in refs if a['mode'] == 'cfc128' and
                 all(a[k] == r[k] for k in ['subject', 'training_seed', 'loss_model', 'rate', 'mask_seed'])]
        assert len(match) == 1
        assert match[0]['test_samples'] == r['test_samples']
        assert np.isclose(match[0]['remaining_fraction'], r['remaining_fraction'], atol=1e-12)
    groups = []
    for mode in ['lstm128', 'lstm63', 'cfc128'] + MODES:
        for loss in ['iid', 'burst']:
            for rate in [0., .5]:
                persons = []
                for subject in SUBJECTS:
                    selected = [r for r in rows if (r['mode'], r['subject'], r['loss_model'], r['rate']) ==
                                (mode, subject, loss, rate)]
                    if len(selected) == (1 if rate == 0 else 5):
                        persons.append({k: float(np.mean([r[k] for r in selected])) for k in ['accuracy', 'f1_macro']})
                if len(persons) == 3:
                    groups.append(dict(mode=mode, loss_model=loss, rate=rate, subjects=3,
                                       **{k: float(np.mean([r[k] for r in persons])) for k in ['accuracy', 'f1_macro']}))
    for r in groups:
        clean = next(a for a in groups if a['mode'] == r['mode'] and a['loss_model'] == r['loss_model'] and a['rate'] == 0)
        r['macro_f1_change_pp'] = 100 * (r['f1_macro'] - clean['f1_macro'])
    save(OUT / 'results_summary.json', dict(groups=groups, results=rows,
         averaging='Mean of masks within each subject, then equal mean over three subjects; seed1 only.',
         paired_reference_checks='mask IDs, test counts and retained fractions agree'))
    evaluation._write_csv(OUT / 'results_summary.csv', groups)


def launch(args, label, job):
    while free_gpu_mib() < 2048:
        status('waiting_for_gpu_memory', job=job)
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            return False
        time.sleep(15)
    if shutil.disk_usage(ROOT).free < 1024 ** 3:
        raise RuntimeError('Less than1GiB disk reserve')
    if (OUT / 'STOP_AFTER_CURRENT').exists():
        return False
    log = OUT / (label + '.log')
    with log.open('a') as stream:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve())] + args,
                                 cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        status('running', job=job, child_pid=child.pid, log=str(log))
        print(json.dumps(dict(event='started', label=label, job=job)), flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f'Job failed ({code}): {log}')
    print(json.dumps(dict(event='completed', label=label)), flush=True)
    return True


def main(prepare_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = prepare()
    if prepare_only:
        print(json.dumps(dict(new_trainings=9, preflight=plan['preflight'])))
        return
    assert not (OUT / 'queue_status.json').exists(), 'Inspect existing queue before restart'
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    for ref in plan['references']:
        assert sha(read(ref['path'])['source_checkpoint']) == ref['checkpoint_sha256']
    started = time.monotonic()
    completed = 0
    aggregate()
    for j in plan['jobs']:
        if not launch(['--train', j['mode'], str(j['subject']), j['config']],
                      f"train_{j['mode']}_{j['subject']}", j):
            status('stopped_between_jobs', completed_trainings=completed)
            return
        completed += 1
        if not launch(['--evaluate', j['mode'], str(j['subject'])],
                      f"evaluate_{j['mode']}_{j['subject']}", j):
            status('stopped_between_jobs', completed_trainings=completed)
            return
        aggregate()
    status('completed', completed_trainings=completed, elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--train', nargs=3, metavar=('MODE', 'SUBJECT', 'CONFIG'))
    parser.add_argument('--evaluate', nargs=2, metavar=('MODE', 'SUBJECT'))
    args = parser.parse_args()
    try:
        if args.train:
            train(args.train[0], int(args.train[1]), args.train[2])
        elif args.evaluate:
            evaluate_subject(args.evaluate[0], int(args.evaluate[1]))
        else:
            main(args.prepare_only)
    except Exception as error:
        if not args.train and not args.evaluate:
            status('failed', error=repr(error))
        raise
