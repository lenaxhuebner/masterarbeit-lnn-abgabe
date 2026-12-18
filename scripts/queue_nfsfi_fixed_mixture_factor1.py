"""Complete the fixed-half CfC control at factor1, reusing seed10 training."""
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
import queue_nfsfi_gate_ablation as study

ROOT = study.ROOT
OUT = ROOT / 'results/nfs_fi/cfc_fixed_mixture_factor1'
SOURCE = ROOT / 'results/nfs_fi/cfc_gate_ablation_differences/search/seed_10/cfc_fixed_half_lr1p0'
MODE = 'cfc_fixed_half'
study.OUT = OUT
study.base.GPU_MEMORY_FRACTION = .28


def read(path):
    return json.loads(Path(path).read_text())


def status(stage, **extra):
    study.base.save(OUT / 'queue_status.json', dict(stage=stage, pid=os.getpid(), **extra))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = read(SOURCE / 'config.json')
    assert cfg['seed'] == 10 and cfg['cfc_gate_mode'] == 'fixed_half'
    assert cfg['parameter_count'] == 59978 and cfg['readout'] == 'mean'
    assert cfg['feature_control']['mode'] == 'amplitude_difference'
    assert cfg['pt_lr'] == .0001 and cfg['ft_mlp_lr'] == .003 and cfg['ft_temporal_lr'] == .0009
    assert cfg['pt_weight_decay'] == cfg['ft_weight_decay'] == .001
    validation = read(SOURCE / 'validation_results.json')
    assert validation['test_evaluated'] is False
    files = [Path(__file__).resolve(), ROOT/'scripts/queue_nfsfi_gate_ablation.py',
             ROOT/'scripts/run_nfsfi_validation_comparison.py', ROOT/'scripts/nfsfi_cfc_gate_ablation.py',
             study.SPLIT, SOURCE/'best_finetuning.pt']
    protocol = dict(target=1, seeds=[10,11,12], factor=1, new_trainings=2,
        seed10_source=str(SOURCE), seed10_policy='Copy existing validation-selected checkpoint; evaluate once without retraining',
        policy='Factor1 fixed by user; no further LR search. Same model and training parameters as prior factor1 CfC controls. Known exploratory test.',
        parameters=59978, pt_epochs=50, ft_epochs=200, feature='amplitude_difference',
        pt_lr=.0001, ft_mlp_lr=.003, ft_temporal_lr=.0009, pt_weight_decay=.001, ft_weight_decay=.001,
        gpu_memory_fraction=.28, min_free_gpu_mib=2048,
        sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json') == protocol
    else:
        study.base.save(OUT/'protocol.json', protocol)
        snap=OUT/'source_snapshot'; snap.mkdir(exist_ok=True)
        for p in files[:4]: shutil.copy2(p,snap/p.name)
        folder=OUT/'final/seed_10'/MODE; folder.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','validation_results.json','best_finetuning.pt','history.json']:
            shutil.copy2(SOURCE/name,folder/name)
        study.base.save(OUT/'selection.json',dict(locked_before_test=True,
            criterion='User-specified factor1; no hyperparameter selection in this extension',
            selected={MODE:dict(mode=MODE,factor=1.,folder=str(folder),config=cfg,validation=validation)}))


def aggregate():
    rows=[]
    for seed in [10,11,12]:
        path=OUT/f'final/seed_{seed}'/MODE
        if (path/'results.json').exists():
            rows.append(dict(seed=seed,folder=str(path),result=read(path/'results.json')))
    metrics={}
    for key in ['test_accuracy','test_macro_f1']:
        values=[r['result'][key] for r in rows]
        if values: metrics[key]=dict(mean=float(np.mean(values)),
            sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None)
    study.base.save(OUT/'summary.json',dict(model=MODE,factor=1,target=1,completed=len(rows),planned=3,
        results=rows,metrics=metrics,seed10_reused_training=True))
    return len(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock=(OUT/'queue.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if (OUT/'queue_status.json').exists(): raise RuntimeError('Inspect existing queue before restart')
    started=time.monotonic()
    for seed in [10,11,12]:
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists(): status('stopped_between_runs'); return
            if shutil.disk_usage(ROOT).free < 1024**3: raise RuntimeError('Less than 1 GiB disk reserve')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=2048: break
            status('waiting_for_gpu_memory',seed=seed,free_mib=free);time.sleep(15)
        logpath=OUT/f'seed_{seed}.log'
        with logpath.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--seed',str(seed)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',seed=seed,task='evaluate_existing' if seed==10 else 'training',
                   child_pid=child.pid,log=str(logpath),completed_evaluations=aggregate())
            print(json.dumps(dict(event='started',seed=seed,log=str(logpath))),flush=True)
            code=child.wait()
        if code: raise RuntimeError(f'Seed{seed} failed with exit{code}; see {logpath}')
        print(json.dumps(dict(event='completed',seed=seed,completed_evaluations=aggregate())),flush=True)
    status('completed',completed_evaluations=aggregate(),elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[10,11,12])
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    try:
        if args.prepare_only: prepare()
        elif args.seed==10: study.evaluate_selected(MODE)
        elif args.seed is not None: study.train(MODE,1.,args.seed)
        else: main()
    except Exception as error:
        if args.seed is None: status('failed',error=repr(error))
        raise
