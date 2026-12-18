"""Parameter-matched GRU98 control for the five-target amplitude-difference study."""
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
import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/parameter_matched_gru_differences'
SPLITS=ROOT/'results/nfs_fi/overnight_mean_time'
JOBS=[dict(target=target,seed=seed) for seed in [10,11,12] for target in range(1,6)]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def folder(job):return OUT/f"target_{job['target']:02d}"/f"seed_{job['seed']}"


def reference(job,case):
    if job['target']==1:
        return ((ROOT/'results/nfs_fi/amplitude_differences_target1_seed10') if job['seed']==10 else
                ROOT/'results/nfs_fi/amplitude_difference_confirmation_target1'/f"seed_{job['seed']}")/case
    return ROOT/'results/nfs_fi/amplitude_overnight/differences'/f"target_{job['target']:02d}"/f"seed_{job['seed']}"/case


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    small=base.Model('gru',readout='mean',input_size=118)
    cfc=base.Model('cfc',readout='mean',input_size=118)
    wide=base.Model('gru',readout='mean',input_size=118,gru_hidden_size=98)
    target=sum(p.numel() for p in cfc.parameters())
    count=sum(p.numel() for p in wide.parameters())
    fixed=sum(p.numel() for n,p in small.named_parameters()
              if not n.startswith(('model.gru.','model.fc.0.')))
    counts={h:fixed+3*h*(64+h+2)+32*h+32 for h in range(1,513)}
    assert min(counts,key=lambda h:(abs(counts[h]-target),h))==98
    assert count==counts[98]==76258 and target==76490
    files=[Path(__file__).resolve(),ROOT/'scripts/run_nfsfi_validation_comparison.py']
    files += [SPLITS/f'target_{t:02d}/splits.json' for t in range(1,6)]
    for job in JOBS:
        split_path=SPLITS/f"target_{job['target']:02d}/splits.json"
        for case in ['gru_no_time','cfc_real','cfc_constant']:
            cfg=json.loads((reference(job,case)/'config.json').read_text())
            assert cfg['splits_sha256']==hashlib.sha256(split_path.read_bytes()).hexdigest()
            assert cfg['feature_control']['mode']=='amplitude_difference'
            assert cfg['seed']==job['seed'] and cfg['readout']=='mean'
            assert (reference(job,case)/'results.json').exists()
    protocol=dict(jobs=JOBS,planned_training_runs=15,hidden=98,input_features=118,
        parameter_count=count,cfc_parameter_count=target,original_gru_parameter_count=51914,
        relative_count_difference=(count-target)/target,
        size_choice='Nearest total parameter count over integer GRU widths1..512; chosen without training or validation/test scores',
        architecture='Keep packet MLP118->128->64 and projection output32->32/classifier32->10. Replace GRU64->64 with GRU64->98 and projection98->32.',
        features='117 adjacent amplitude differences plus zero channel; first vector zero; no additional normalization, RSSI, phase, time embedding or loss augmentation',
        timing='GRU receives no direct deltas, as existing reference',
        training=dict(pt_epochs=50,ft_epochs=200,pt_lr=.001,pt_weight_decay=.01,
                      ft_mlp_lr=.003,ft_temporal_lr=.0009,ft_weight_decay=.001,readout='mean'),
        selection='Best source-validation PT checkpoint, then best target-validation FT checkpoint; test once at end',
        aggregation='Seed mean/sample SD within each target, then equal weight across five target means; paired seed/target accuracy differences',
        limitations='Size control only; original model-specific learning rates retained, no equal-budget new hyperparameter search. Known exploratory tests; same data/splits, different-sized recurrent/projection initialization.',
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        base.save(path,protocol)
        snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for p in files[:2]:shutil.copy2(p,snap/p.name)


def aggregate():
    rows=[]
    metrics=['test_accuracy','test_macro_f1']
    for job in JOBS:
        path=folder(job)/'gru98/results.json'
        if not path.exists():continue
        results={'gru98':json.loads(path.read_text())}
        for case in ['gru_no_time','cfc_real','cfc_constant']:
            results[case]=json.loads((reference(job,case)/'results.json').read_text())
        rows.append(dict(**job,results={k:{m:r[m] for m in metrics} for k,r in results.items()},
                         result_path=str(path)))
    groups=[]
    for target in range(1,6):
        values=[r for r in rows if r['target']==target]
        for case in ['gru98','gru_no_time','cfc_real','cfc_constant']:
            if values:groups.append(dict(target=target,case=case,n=len(values),**{
                m:dict(mean=float(np.mean([v['results'][case][m] for v in values])),
                    sample_std=float(np.std([v['results'][case][m] for v in values],ddof=1)) if len(values)>1 else None)
                for m in metrics}))
    overall={}
    for case in ['gru98','gru_no_time','cfc_real','cfc_constant']:
        complete=[r for r in groups if r['case']==case and r['n']==3]
        if len(complete)==5:overall[case]={m:float(np.mean([r[m]['mean'] for r in complete])) for m in metrics}
    paired=[dict(target=r['target'],seed=r['seed'],**{case+'_minus_gru98':{
        m:r['results'][case][m]-r['results']['gru98'][m] for m in metrics}
        for case in ['gru_no_time','cfc_real','cfc_constant']}) for r in rows]
    base.save(OUT/'summary.json',dict(completed=len(rows),planned=15,results=rows,
        per_target=groups,equal_target_mean_complete_only=overall,paired_differences=paired,
        note='Partial results are not final five-target estimates. SD across seeds, not people. Size control with unchanged model-specific training settings.'))
    return len(rows)


def worker(index):
    job=JOBS[index];base.OUT=folder(job)
    base.run('gru',readout='mean',pt_lr=.001,pt_weight_decay=.01,
        run_name='gru98',seed=job['seed'],splits_override=SPLITS/f"target_{job['target']:02d}/splits.json",
        time_mode='no_embedding',feature_mode='amplitude_difference',gru_hidden_size=98)
    cfg=json.loads((base.OUT/'gru98/config.json').read_text())
    ref=json.loads((reference(job,'gru_no_time')/'config.json').read_text())
    for key in ['seed','splits_sha256','feature_control','timing_control','readout','batch_size',
                'pt_epochs','ft_epochs','pt_lr','pt_weight_decay','ft_mlp_lr','ft_temporal_lr','ft_weight_decay']:
        assert cfg[key]==ref[key],key
    assert cfg['parameter_count']==76258


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();aggregate()
    if prepare_only:return
    started=time.monotonic()
    for index,job in enumerate(JOBS):
        path=folder(job)/'gru98'
        if (path/'results.json').exists():continue
        if (path/'metrics.jsonl').exists():raise RuntimeError(f'Existing incomplete run: {path}')
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_job=job);return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB free disk reserve')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',next_job=job,free_mib=free);time.sleep(15)
        log_path=OUT/f"target{job['target']}_seed{job['seed']}.log"
        with log_path.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--index',str(index)],
                                   cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',job=job,child_pid=child.pid,completed=aggregate(),planned=15,log=str(log_path))
            print(json.dumps(dict(event='started',job=job,log=str(log_path))),flush=True)
            code=child.wait()
        if code:raise RuntimeError(f'{job} failed: exit{code}; see {log_path}')
        print(json.dumps(dict(event='completed',job=job,completed=aggregate())),flush=True)
    status('completed',completed=aggregate(),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--index',type=int,choices=range(15))
    args=parser.parse_args()
    try:
        if args.index is not None:worker(args.index)
        else:main(args.prepare_only)
    except Exception as error:
        import traceback
        if args.index is None:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
