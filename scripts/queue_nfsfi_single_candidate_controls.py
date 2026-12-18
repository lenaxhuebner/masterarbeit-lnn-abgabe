"""Fixed-factor1 one-candidate and no-backbone controls, target1, three seeds."""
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

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/single_candidate_controls_factor1'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
ARCH={
    'single_backbone128': dict(gate='single',backbone=128,hidden=64,parameters=51722),
    'single_backbone256': dict(gate='single',backbone=256,hidden=64,parameters=76426),
    'single_no_backbone64': dict(gate='single_no_backbone',backbone=128,hidden=64,parameters=35210),
    'single_no_backbone184': dict(gate='single_no_backbone',backbone=128,hidden=184,parameters=76610),
}
JOBS=[dict(mode=m,seed=s) for s in [10,11,12] for m in ARCH]
base.GPU_MEMORY_FRACTION=.28


def read(path): return json.loads(Path(path).read_text())


def status(stage,**extra):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**extra))


def model(a):
    return base.Model('cfc',readout='mean',input_size=118,cfc_gate_mode=a['gate'],
        cfc_backbone_units=a['backbone'],cfc_hidden_size=a['hidden'])


def common_hash(m):
    h=hashlib.sha256()
    for name,v in m.state_dict().items():
        if '.gru.' not in name: h.update(name.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__).resolve(),ROOT/'scripts/run_nfsfi_validation_comparison.py',
           ROOT/'scripts/nfsfi_cfc_gate_ablation.py',SPLIT]
    protocol=dict(target=1,seeds=[10,11,12],training_runs=12,factor=1,architectures=ARCH,
        representation='117 adjacent amplitude differences plus zero channel; first vector0, no time division or extra zscore',
        shared='Original packet MLP118->128->64; projection/state->32->32->10; masked mean; same split and replay protocol',
        equations=dict(single='h=tanh(ff1(backbone(concat(x,h_previous))))',
                       single_no_backbone='h=tanh(W*concat(x,h_previous)+b)'),
        removed='Both gate heads and second candidate structurally deleted; no inactive heads counted',
        learning=dict(pt_lr=.0001,ft_mlp_lr=.003,ft_temporal_lr=.0009,pt_weight_decay=.001,ft_weight_decay=.001),
        epochs=dict(pretraining=50,finetuning=200),
        selection='No LR search. Fixed factor1. PT checkpoint by source validation loss; FT checkpoint by target validation loss; evaluate test only after training.',
        matching='Nearest architecture widths to full CfC76490. Single B256 has76426. No-backbone H184 has76610; enlarged state and changed projection are additional confounds. B128/H64 comparisons preserve shared outer-layer initialization.',
        baseline_reference='Per-seed untrained same-architecture outer-layer hashes, not additional trained baselines',
        limitations='Known exploratory target1 test, three seeds on same test. Capacity matching changes architecture. Actual times ignored by all new cells.',
        gpu_memory_fraction=.28,min_free_gpu_mib=2048,
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    for name,a in ARCH.items():
        m=model(a); assert sum(p.numel() for p in m.parameters())==a['parameters'],name
    if (OUT/'protocol.json').exists(): assert read(OUT/'protocol.json')==protocol
    else:
        base.save(OUT/'protocol.json',protocol)
        snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for p in files[:3]:shutil.copy2(p,snap/p.name)
    split_hash=hashlib.sha256(json.dumps(read(SPLIT),indent=2,allow_nan=False).encode()).hexdigest()
    for job in JOBS:
        torch.manual_seed(job['seed']); m=model(ARCH[job['mode']])
        base.save(OUT/f"initialization/seed_{job['seed']}_{job['mode']}.json",
                  dict(common_initial_sha256=common_hash(m),splits_sha256=split_hash,
                       note='Untrained initialization reference; enlarged state changes projection'))


def train(job):
    a=ARCH[job['mode']];base.OUT=OUT/f"seed_{job['seed']}"
    base.run('cfc',readout='mean',run_name=job['mode'],seed=job['seed'],
        pt_lr=.0001,pt_weight_decay=.001,ft_mlp_lr=.003,ft_temporal_lr=.0009,
        splits_override=SPLIT,time_mode='no_embedding',feature_mode='amplitude_difference',
        cfc_gate_mode=a['gate'],cfc_backbone_units=a['backbone'],cfc_hidden_size=a['hidden'],
        baseline_config=OUT/f"initialization/seed_{job['seed']}_{job['mode']}.json")


def aggregate():
    rows=[]
    for job in JOBS:
        p=OUT/f"seed_{job['seed']}"/job['mode']
        if (p/'results.json').exists():rows.append(dict(**job,folder=str(p),result=read(p/'results.json')))
    groups={}
    for mode in ARCH:
        a=[r['result'] for r in rows if r['mode']==mode]
        if a: groups[mode]=dict(n=len(a),**{k:dict(mean=float(np.mean([r[k] for r in a])),
            sample_std=float(np.std([r[k] for r in a],ddof=1)) if len(a)>1 else None)
            for k in ['test_accuracy','test_macro_f1']})
    base.save(OUT/'summary.json',dict(completed=len(rows),planned=12,results=rows,per_condition=groups))
    return len(rows)


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:return
    if (OUT/'queue_status.json').exists():raise RuntimeError('Inspect existing queue before restart')
    started=time.monotonic()
    for index,job in enumerate(JOBS):
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',completed=index);return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=2048:break
            status('waiting_for_gpu_memory',job=job,free_mib=free,completed=index);time.sleep(15)
        logpath=OUT/f"seed_{job['seed']}_{job['mode']}.log"
        with logpath.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--job',str(index)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',job=job,child_pid=child.pid,completed=index,planned=12,log=str(logpath))
            print(json.dumps(dict(event='started',**job)),flush=True)
            code=child.wait()
        if code:raise RuntimeError(f'Worker failed ({code}): {logpath}')
        print(json.dumps(dict(event='completed',**job,completed=aggregate())),flush=True)
    status('completed',completed=aggregate(),planned=12,elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--job',type=int)
    args=parser.parse_args()
    try:
        if args.job is not None:train(JOBS[args.job])
        else:main(args.prepare_only)
    except Exception as error:
        if args.job is None:status('failed',error=repr(error))
        raise
