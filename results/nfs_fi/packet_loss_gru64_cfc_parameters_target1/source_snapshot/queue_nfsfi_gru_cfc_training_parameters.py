"""GRU98 control with CfC training parameters, differences, target1, three seeds."""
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
OUT=ROOT/'results/nfs_fi/gru98_cfc_training_parameters_target1'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
SEEDS=[10,11,12]
base.GPU_MEMORY_FRACTION=.28
FEATURE_MODE='amplitude_difference'
INPUT_SIZE=118
PARAMETERS=76258
HIDDEN_SIZE=98
RUN_NAME='gru98'
INPUT_DESCRIPTION='117 adjacent amplitude differences plus zero channel; first vector zero; no division by dt; no extra zscore, time embedding or loss augmentation'
WORKER_SCRIPT=Path(__file__).resolve()
EXTRA_SOURCES=[]


def read(path):return json.loads(Path(path).read_text())


def reference(seed):
    return ROOT/f'results/nfs_fi/parameter_matched_gru_differences/target_01/seed_{seed}/gru98'


def reference_config(seed):return read(reference(seed)/'config.json')


def status(stage,**extra):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**extra))


def free_gpu_mib():
    probe=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,timeout=20)
    if probe.returncode==0:return int(probe.stdout.splitlines()[0])
    # Query CUDA in a short-lived child: do not retain a GPU context in the queue.
    probe=subprocess.run([sys.executable,'-c',
        'import torch; assert torch.cuda.is_available(); print(torch.cuda.mem_get_info(0)[0]//1024**2)'],
        capture_output=True,text=True,timeout=30)
    if probe.returncode:raise RuntimeError('CUDA memory query failed: '+probe.stderr[-1000:])
    print(json.dumps(dict(event='gpu_memory_check',method='CUDA fallback; NVML unavailable')),flush=True)
    return int(probe.stdout.strip().splitlines()[-1])


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__).resolve(),ROOT/'scripts/run_nfsfi_validation_comparison.py',SPLIT]+EXTRA_SOURCES
    files += [reference(s)/'config.json' for s in SEEDS]
    protocol=dict(target=1,seeds=SEEDS,model=f'GRU{HIDDEN_SIZE}',parameters=PARAMETERS,training_runs=3,
        feature_mode=FEATURE_MODE,inputs=INPUT_DESCRIPTION,
        changed=dict(pt_lr=dict(old=.001,new=.0001),pt_weight_decay=dict(old=.01,new=.001)),
        unchanged=dict(pt_epochs=50,ft_epochs=200,ft_mlp_lr=.003,ft_temporal_lr=.0009,
            ft_weight_decay=.001,readout='mean',batch_size=64,replay_batch_size=128),
        selection='Fixed CfC training parameters; no new LR search. Source-validation PT checkpoint, target-validation FT checkpoint. Test once after selection.',
        comparison='Paired against reference GRU runs on identical splits and seeds; verify identical initial weights and input/time metadata.',
        limitations='Known exploratory target1 test; both PT LR and weight decay change together; cannot separate their individual effects. Same test across seeds.',
        gpu_memory_fraction=.28,min_free_gpu_mib=2048,
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    for seed in SEEDS:
        cfg=reference_config(seed)
        assert cfg['parameter_count']==PARAMETERS and cfg['feature_control']['mode']==FEATURE_MODE
        assert cfg['pt_lr']==.001 and cfg['pt_weight_decay']==.01
        assert cfg['ft_mlp_lr']==.003 and cfg['ft_temporal_lr']==.0009 and cfg['ft_weight_decay']==.001
        assert cfg['readout']=='mean' and cfg['pt_epochs']==50 and cfg['ft_epochs']==200
        torch.manual_seed(seed)
        model=base.Model('gru',readout='mean',input_size=INPUT_SIZE,gru_hidden_size=HIDDEN_SIZE)
        h=hashlib.sha256()
        for name,value in model.state_dict().items():
            h.update(name.encode());h.update(value.detach().numpy().tobytes())
        assert h.hexdigest()==cfg['full_initial_sha256'], 'Initialization differs from reference GRU'
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:
        base.save(OUT/'protocol.json',protocol)
        snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for p in files[:2]+EXTRA_SOURCES:shutil.copy2(p,snap/p.name)


def train(seed):
    base.OUT=OUT/f'seed_{seed}'
    base.run('gru',readout='mean',run_name=RUN_NAME,seed=seed,
        pt_lr=.0001,pt_weight_decay=.001,ft_mlp_lr=.003,ft_temporal_lr=.0009,
        splits_override=SPLIT,time_mode='no_embedding',feature_mode=FEATURE_MODE,
        gru_hidden_size=HIDDEN_SIZE)


def aggregate():
    rows=[]
    for seed in SEEDS:
        path=OUT/f'seed_{seed}'/RUN_NAME
        if not (path/'results.json').exists():continue
        cfg=read(path/'config.json');old_cfg=reference_config(seed)
        for key in ['full_initial_sha256','splits_sha256','feature_control','timing_control','parameter_count']:
            assert cfg[key]==old_cfg[key],key
        new=read(path/'results.json');old=read(reference(seed)/'results.json')
        a=np.load(path/'test_predictions.npz');b=np.load(reference(seed)/'test_predictions.npz')
        np.testing.assert_array_equal(a['sample_ids'],b['sample_ids'])
        np.testing.assert_array_equal(a['y_true'],b['y_true'])
        assert abs(np.mean(a['y_pred']==a['y_true'])-new['test_accuracy'])<1e-12
        rows.append(dict(seed=seed,folder=str(path),result=new,previous_result=old,
            change={k:new[k]-old[k] for k in ['test_accuracy','test_macro_f1']}))
    def metrics(field):
        return {key:dict(mean=float(np.mean([r[field][key] for r in rows])),
            sample_std=float(np.std([r[field][key] for r in rows],ddof=1)) if len(rows)>1 else None)
            for key in ['test_accuracy','test_macro_f1']} if rows else {}
    base.save(OUT/'summary.json',dict(completed=len(rows),planned=3,results=rows,
        metrics=metrics('result'),previous_metrics=metrics('previous_result'),paired_change=metrics('change')))
    return len(rows)


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:return
    if (OUT/'queue_status.json').exists():raise RuntimeError('Inspect existing queue before restarting')
    started=time.monotonic()
    for seed in SEEDS:
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',completed=aggregate());return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
            free=free_gpu_mib()
            if free>=2048:break
            status('waiting_for_gpu_memory',seed=seed,free_mib=free);time.sleep(15)
        logpath=OUT/f'seed_{seed}.log'
        with logpath.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(WORKER_SCRIPT),'--seed',str(seed)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',seed=seed,child_pid=child.pid,log=str(logpath),completed=aggregate(),planned=3)
            print(json.dumps(dict(event='started',seed=seed)),flush=True)
            code=child.wait()
        if code:raise RuntimeError(f'Seed {seed} failed ({code}): {logpath}')
        print(json.dumps(dict(event='completed',seed=seed,completed=aggregate())),flush=True)
    status('completed',completed=aggregate(),planned=3,elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    try:
        if args.seed is not None:train(args.seed)
        else:main(args.prepare_only)
    except Exception as error:
        if args.seed is None:status('failed',error=repr(error))
        raise
