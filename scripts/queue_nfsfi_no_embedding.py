"""Append GRU/CfC controls without embedding after the original overnight queue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_nfsfi_validation_comparison as base
import queue_nfsfi_overnight as night

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/overnight_no_embedding'
JOBS=[dict(id=f's{seed}_{kind}',seed=seed,model=kind) for seed in [10,11,12] for kind in ['gru','cfc']]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def worker(job):
    base.OUT=OUT/f'seed_{job["seed"]}'
    reference=(night.OLD/'gru_mean/config.json' if job['seed']==10 else
               night.OUT/'target_01'/f'seed_{job["seed"]}'/'gru/config.json')
    base.run(job['model'],readout='mean',pt_lr=.001 if job['model']=='gru' else .0001,
        pt_weight_decay=.01 if job['model']=='gru' else .001,seed=job['seed'],
        splits_override=night.OUT/'target_01/splits.json',baseline_config=reference,time_mode='no_embedding')


def aggregate():
    results=[]
    for job in JOBS:
        folder=OUT/f'seed_{job["seed"]}'/job['model']
        path=folder/'results.json'
        if not path.exists():continue
        original=(night.OLD/(job['model']+'_mean') if job['seed']==10 else
                  night.OUT/'target_01'/f'seed_{job["seed"]}'/job['model'])
        native=json.loads((original/'results.json').read_text())
        result=json.loads(path.read_text())
        history=json.loads((folder/'history.json').read_text())
        results.append(dict(job=job,result=result,native_reference=native,
            selected_pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']),
            no_embedding_minus_native={k:result[k]-native[k] for k in ['test_accuracy','test_macro_f1']}))
    import numpy as np
    groups={}
    for kind in ['gru','cfc']:
        values=[r for r in results if r['job']['model']==kind]
        if values:groups[kind]=dict(n=len(values),**{metric:dict(
            mean=float(np.mean([r['result'][metric] for r in values])),
            sample_std=float(np.std([r['result'][metric] for r in values],ddof=1)) if len(values)>1 else None,
            mean_paired_difference=float(np.mean([r['no_embedding_minus_native'][metric] for r in values])))
            for metric in ['test_accuracy','test_macro_f1']})
    base.save(OUT/'summary.json',dict(completed=len(results),planned=6,results=results,per_model=groups))
    return len(results)


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base.save(OUT/'protocol.json',dict(target=1,seeds=[10,11,12],models=['gru','cfc'],
        jobs=JOBS,pt_epochs=50,ft_epochs=200,readout='mean',
        intervention='All16 time-embedding channels zero for valid packets; padding remains -1; other354 features unchanged',
        direct_deltas='Unchanged true deltas for CfC; ignored by GRU',
        split=str(night.OUT/'target_01/splits.json'),
        settings='Same model-specific PT and shared FT settings as native night jobs',
        scheduling='Wait for original overnight queue lock before starting; no training interruption',
        limitations='One target, 3 seeds, previously inspected test, official domain normalization retained'))
    original_lock=(night.OUT/'queue.lock').open('a')
    while True:
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_before_start');return
        try:
            fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            status('waiting_for_original_queue',original_status=str(night.OUT/'queue_status.json'))
            time.sleep(15)
    original_status=json.loads((night.OUT/'queue_status.json').read_text())
    if original_status['stage'] not in ('completed','completed_with_failures'):
        raise RuntimeError('Original queue did not complete; refusing automatic follow-up after stop/failure')
    failures=[]
    for job in JOBS:
        folder=OUT/f'seed_{job["seed"]}'/job['model']
        if (folder/'results.json').exists():continue
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_job=job['id']);return
        if (folder/'metrics.jsonl').exists():
            failures.append(dict(job=job['id'],reason='Unfinished run; refusing overwrite'));continue
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_job=job['id']);return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than 1GiB disk reserve')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',job=job['id'],free_mib=free);time.sleep(15)
        log_path=OUT/(job['id']+'.log')
        with log_path.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--job',job['id']],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',job=job['id'],child_pid=child.pid,completed=aggregate(),log=str(log_path))
            code=child.wait()
        if code:failures.append(dict(job=job['id'],exit_code=code))
        base.save(OUT/'failures.json',failures)
        aggregate()
    status('completed_with_failures' if failures else 'completed',completed=aggregate(),failures=failures)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',choices=[j['id'] for j in JOBS])
    args=parser.parse_args()
    try:
        if args.job:
            job=next(j for j in JOBS if j['id']==args.job);worker(job)
        else:queue()
    except Exception as error:
        import traceback
        if args.job:base.save(OUT/f'seed_{job["seed"]}'/job['model']/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
