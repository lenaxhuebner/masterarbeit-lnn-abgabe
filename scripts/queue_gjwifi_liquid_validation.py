"""Prepare and run all three fixed GJWiFi E1 splits; validation only."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import inspect
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.gjwifi_liquid_extension import build_model
from src.experiments.gjwifi.run import load_gjwifi_experiment_dataset
from src.experiments.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gjwifi/liquid_validation_e1"
MANIFESTS = ROOT / "data/manifests/gjwifi/paper_6class/train_validation_all_subjects/environment_1"
BASE = ROOT / "configs/gjwifi/generated/e1_mlp_cfc_validation_search_equal_budget/t04.json"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def state_hash(model):
    h = hashlib.sha256()
    # Nominal time differs intentionally; learned weights must match exactly.
    for name, tensor in model.state_dict().items():
        if name.endswith("nominal_dt"):
            continue
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def cpu_preflight():
    torch.set_num_threads(2)
    checks = {}
    for kind in ("ltc", "cfc_autoncp"):
        torch.manual_seed(1)
        model = build_model(kind)
        model.eval()
        x = torch.randn(2, 5, 90)
        dt = torch.rand(2, 5) * .01; dt[:, 0] = 0
        lengths = torch.tensor([5, 3])
        result = model(x, dt, lengths)
        torch.testing.assert_close(result[1], model(x[1:2, :3], dt[1:2, :3])[0], atol=2e-6, rtol=2e-5)
        assert torch.isfinite(result).all()
        padded = x.clone(); padded[1, 3:] = 100
        torch.testing.assert_close(result, model(padded, dt, lengths))
        model.train()
        loss = nn_loss(model(x, dt, lengths))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if kind == "ltc":
            # Checkpointing changes memory/computation only, not outputs or gradients.
            model.zero_grad(set_to_none=True)
            model.temporal_model.checkpoint_steps = False
            # Disable encoder dropout for the direct comparison below.
            model.train(); model.encoder.eval()
            plain = model(x, dt, lengths); nn_loss(plain).backward()
            direct = {n: p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True); model.temporal_model.checkpoint_steps = True
            recomputed = model(x, dt, lengths); nn_loss(recomputed).backward()
            torch.testing.assert_close(plain, recomputed)
            for n,p in model.named_parameters():
                if n in direct:
                    torch.testing.assert_close(p.grad, direct[n], atol=1e-6, rtol=1e-4)
        torch.manual_seed(1); real = build_model(kind)
        torch.manual_seed(1); constant = build_model(kind, constant_dt=.003)
        assert state_hash(real) == state_hash(constant)
        constant.eval()
        torch.testing.assert_close(constant(x, dt, lengths), constant(x, dt * 10, lengths))
        checks[kind] = {"parameters": sum(p.numel() for p in real.parameters()),
                        "initial_weight_sha256": state_hash(real), "passed": True}
    return checks


def nn_loss(logits):
    return torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1], device=logits.device))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = cpu_preflight()
    base = json.loads(BASE.read_text())
    source_paths = [Path(__file__), ROOT/'scripts/gjwifi_liquid_extension.py',
                    ROOT/'src/models/cfc.py', ROOT/'src/experiments/runner.py',
                    ROOT/'src/data/gjwifi/dataset.py', BASE]
    snapshots = {}
    for path in source_paths:
        relative = path.relative_to(ROOT)
        target = OUT/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        snapshots[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = {"base": str(BASE.relative_to(ROOT)), "training_seed": 1,
        "source_sha256": snapshots,
        "environment": {"python":sys.version,"torch":torch.__version__,
                        "ncps":importlib.metadata.version('ncps')},
        "split_seeds": [42, 43, 44], "evaluate_test": False,
        "models": ["ltc", "cfc_autoncp"], "time_modes": ["real", "constant"],
        "training": base, "jobs": [], "preflight": checks,
        "notes": ["No model-specific HPO; inherited CfC training settings.",
                  "Same hidden size, not matched parameter budgets.",
                  "AutoNCP full 128-dimensional hidden state feeds existing readout; 32 motor units.",
                  "Constant positive dt is pooled over training windows only; first dt zero.",
                  "Existing GPU jobs are left running; new jobs run serially, waiting if GPU memory is insufficient."]}
    for split in (42, 43, 44):
        manifest = MANIFESTS / f"split_seed_{split}.csv"
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        recordings = {}
        for row in rows:
            recordings.setdefault(row['recording_id'], set()).add(row['split'])
        assert all(len(v) == 1 for v in recordings.values())
        assert {r['split'] for r in rows} == {'train', 'validation'}
        assert {int(r['subject']) for r in rows} == set(range(1, 11))
        bundle = load_gjwifi_experiment_dataset(manifest, 1,
            processed_root=base['processed_root'], normalization_mode='recording_minmax')
        total, count = 0., 0
        # Use exactly the float32 relative times used by the production loader,
        # without unnecessarily loading amplitude arrays.
        for idx in bundle.train_indices:
            row = bundle.dataset.rows[int(idx)]
            times = np.asarray(bundle.dataset._shard(row['times_relative_path'], times=True)
                    [int(row['frame_start']):int(row['frame_stop'])], dtype=np.float32).copy()
            times -= times[0]
            gaps = np.diff(times); gaps = gaps[gaps > 0]
            total += float(gaps.sum(dtype=np.float64)); count += len(gaps)
        assert count > 0
        constant = total/count
        stats = {"manifest": str(manifest.relative_to(ROOT)),
                 "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 "train_windows": len(bundle.train_indices),
                 "validation_windows": len(bundle.validation_indices),
                 "positive_training_gaps": count, "constant_dt_seconds": constant}
        for kind in ('cfc_autoncp', 'ltc'):
            for mode in ('real', 'constant'):
                job = dict(stats, split_seed=split, model=kind, time_mode=mode,
                           id=f"split_{split}_{kind}_{mode}")
                protocol['jobs'].append(job)
        del bundle
    write(OUT / 'protocol.json', protocol)
    write(OUT / 'status.json', {"state": "prepared", "completed": 0, "planned": 12})
    return protocol


def run_job(job):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required: refusing an accidental CPU training run")
    # Verify an actual CUDA operation rather than device discovery alone.
    torch.ones(1, device='cuda').add_(1); torch.cuda.synchronize()
    base = json.loads(BASE.read_text())
    folder = OUT / job['id']; folder.mkdir(parents=True, exist_ok=True)
    def loader(path, seed):
        return load_gjwifi_experiment_dataset(path, seed,
            processed_root=base['processed_root'], normalization_mode=base['normalization_mode'])
    def factory(**settings):
        assert settings['hidden_size'] == 128 and settings['num_layers'] == 1
        assert settings['lstm_aggregation'] == 'last_attention_max_attention_std'
        model = build_model(job['model'], job['constant_dt_seconds'] if job['time_mode'] == 'constant' else None)
        model.experiment_metadata.update(job)
        write(folder/'initialization.json', {"weight_sha256": state_hash(model),
            "parameters": sum(p.numel() for p in model.parameters()), **model.experiment_metadata})
        torch.save(model.state_dict(), folder/'initial_state.pt')
        return model
    keys = inspect.signature(run_experiment).parameters
    settings = {k:v for k,v in base.items() if k in keys}
    settings.update(model_name=job['model'], dataset_path=str(ROOT/job['manifest']),
        results_dir=str(folder), seed=1, evaluate_test=False,
        dataset_loader=loader, model_factory=factory)
    write(folder/'settings.json', {k:v for k,v in settings.items() if not callable(v)})
    result = run_experiment(**settings)
    assert result['evaluate_test'] is False and result['device'] == 'cuda'
    write(folder/'completed.json', result)


def summarize(protocol):
    rows = []
    for job in protocol['jobs']:
        path = OUT/job['id']/'completed.json'
        if path.exists():
            d=json.loads(path.read_text())
            rows.append({**job, 'accuracy': d['best_val_accuracy'],
                         'macro_f1': d['best_val_f1_macro'], 'epochs': d['epochs_completed'],
                         'parameters': d['trainable_parameters']})
    write(OUT/'comparison.json', {'rows':rows})
    lines = ['# GJWiFi E1: LTC und CfC-AutoNCP', '',
             'Validierung; drei feste Aufteilungen, Trainings-Seed 1. Keine eigene Hyperparametersuche.', '',
             '| Modell | Zeiten | Aufteilungen | Accuracy in % | Macro-F1 in % |',
             '|---|---|---:|---:|---:|']
    for kind in ('ltc','cfc_autoncp'):
        for mode in ('real','constant'):
            selected=[r for r in rows if r['model']==kind and r['time_mode']==mode]
            if selected:
                acc=np.array([r['accuracy'] for r in selected])*100
                f1=np.array([r['macro_f1'] for r in selected])*100
                sd=lambda a: f'{a.std(ddof=1):.2f}' if len(a)>1 else '–'
                lines.append(f'| {kind} | {mode} | {len(selected)}/3 | {acc.mean():.2f} ± {sd(acc)} | {f1.mean():.2f} ± {sd(f1)} |')
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return len(rows)


def gpu_busy():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True)
    return result.returncode != 0 or not result.stdout.strip().isdigit() or int(result.stdout.strip()) < 2500


def queue(protocol):
    lock = (OUT/'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for job in protocol['jobs']:
        if (OUT/job['id']/'completed.json').exists():
            continue
        completed = summarize(protocol)
        while gpu_busy():
            write(OUT/'status.json', {'state':'waiting_for_gpu', 'completed':completed,
                 'planned':12, 'next_job':job['id'], 'pid':os.getpid(), 'updated_unix':time.time()})
            time.sleep(30)
        write(OUT/'status.json', {'state':'running', 'completed':completed, 'planned':12,
                                'current_job':job['id'], 'pid':os.getpid()})
        path = OUT/job['id']; path.mkdir(exist_ok=True)
        with (path/'run.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', '-m',
                'scripts.queue_gjwifi_liquid_validation', '--job', job['id']], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            write(OUT/'status.json', {'state':'failed', 'job':job['id'],
                                     'returncode':result.returncode, 'completed':completed, 'planned':12})
            raise RuntimeError(f"Failed job {job['id']}; see {path/'run.log'}")
    completed=summarize(protocol)
    assert completed == 12
    for split in (42,43,44):
        for kind in ('ltc','cfc_autoncp'):
            initial=[json.loads((OUT/f'split_{split}_{kind}_{m}'/'initialization.json').read_text())
                     ['weight_sha256'] for m in ('real','constant')]
            assert initial[0]==initial[1], 'Paired initial weights differ'
    write(OUT/'status.json', {'state':'completed','completed':12,'planned':12})


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--job')
    args=parser.parse_args()
    if args.prepare:
        prepare(); print('Prepared 12 jobs with CPU checks and training-only time constants.')
        return
    protocol=json.loads((OUT/'protocol.json').read_text())
    if args.job:
        run_job(next(j for j in protocol['jobs'] if j['id']==args.job))
    else:
        queue(protocol)


if __name__=='__main__':
    main()
