"""Complete fixed-split time controls across targets1-5, seeds10-12."""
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
import queue_nfsfi_overnight as night

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/time_controls_multi_target'
NO_EMBED=ROOT/'results/nfs_fi/overnight_no_embedding'
CONDITIONS=[('gru_native','gru','native'),('cfc_native','cfc','native'),
    ('gru_no_embedding','gru','no_embedding'),('cfc_no_embedding','cfc','no_embedding'),
    ('cfc_constant_cell','cfc','constant_cell'),('cfc_constant_all','cfc','constant_all'),
    ('cfc_no_embedding_constant','cfc','no_embedding_constant')]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def native_dir(target,seed,model):
    if target==1 and seed==10:return night.OLD/(model+'_mean')
    return night.OUT/f'target_{target:02d}'/f'seed_{seed}'/model


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for target in range(1,6):
        split=night.OUT/f'target_{target:02d}/splits.json'
        assert split.exists()
        split_data=json.loads(split.read_text())
        for seed in [10,11,12]:
            for condition,model,mode in CONDITIONS:
                job=dict(id=f't{target:02d}_s{seed}_{condition}',target=target,seed=seed,
                    condition=condition,model=model,time_mode=mode,split=str(split),
                    output=str(OUT/f'target_{target:02d}'/f'seed_{seed}'),run_name=condition)
                if mode=='native':job['reuse']=str(native_dir(target,seed,model))
                elif target==1 and mode=='no_embedding':
                    job['reuse']=str(NO_EMBED/f'seed_{seed}'/model)
                elif target==1 and mode in ('constant_cell','constant_all'):
                    job['reuse']=str(night.OUT/'target_01'/f'seed_{seed}'/('cfc_'+mode))
                if 'reuse' in job:
                    folder=Path(job['reuse'])
                    cfg=json.loads((folder/'config.json').read_text())
                    result=json.loads((folder/'results.json').read_text())
                    assert cfg['seed']==seed and cfg['readout']=='mean' and cfg['model']==model
                    assert cfg['pt_lr']==(.001 if model=='gru' else .0001)
                    assert cfg['pt_weight_decay']==(.01 if model=='gru' else .001)
                    assert result['completed_pt_epochs']==50 and result['completed_ft_epochs']==200
                    if 'timing_control' in cfg:assert cfg['timing_control']['mode']==mode
                    original_split=(night.OLD/'splits.json' if target==1 and seed==10 and mode=='native'
                                    else folder.parent/'splits.json')
                    assert json.loads(original_split.read_text())==split_data
                jobs.append(job)
    protocol=dict(targets=list(range(1,6)),seeds=[10,11,12],jobs=jobs,
        readout='mean',pt_epochs=50,ft_epochs=200,
        pt_gru=dict(lr=.001,weight_decay=.01),pt_cfc=dict(lr=.0001,weight_decay=.001),
        ft=dict(mlp_lr=.003,temporal_lr=.0009,weight_decay=.001,replay_per_class=60),
        control_definitions={
            'native':'Original16 embedding features; true direct CfC deltas',
            'no_embedding':'All16 embedding channels zero; true direct CfC deltas',
            'constant_cell':'Original embedding; constant direct CfC deltas',
            'constant_all':'Constant-interval sin/cos embedding; constant direct CfC deltas',
            'no_embedding_constant':'All16 embedding channels zero; constant direct CfC deltas'},
        constant='Mean positive interval from corresponding source_train only; first/padding delta0',
        selection='Minimum respective validation loss within fixed budget, test after FT selection',
        splits='Exact prior fixed per-target splits reused for every condition/seed',
        limitations=['Exploratory previously inspected tests','Original normalization before split retained',
            'Domains1-5 only','Small target4 classes;148train/40val instead of240/60',
            'Model-specific hyperparameters/search budgets; GRU ignores direct deltas'])
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:base.save(path,protocol)
    return jobs


def location(job):
    return Path(job.get('reuse',str(Path(job['output'])/job['run_name'])))


def mean_std(values):
    return dict(n=len(values),mean=float(np.mean(values)),
        sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None)


def aggregate(jobs):
    results=[]
    for job in jobs:
        folder=location(job)
        if not (folder/'results.json').exists():continue
        history=json.loads((folder/'history.json').read_text())
        results.append(dict(job=job,result=json.loads((folder/'results.json').read_text()),
            selected_pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss'])))
    per_target={};overall={};paired={}
    by_key={(r['job']['target'],r['job']['seed'],r['job']['condition']):r['result'] for r in results}
    for condition,model,mode in CONDITIONS:
        complete=[]
        for target in range(1,6):
            entries=[by_key[(target,s,condition)] for s in [10,11,12] if (target,s,condition) in by_key]
            if not entries:continue
            stats={m:mean_std([r[m] for r in entries]) for m in ['test_accuracy','test_macro_f1']}
            per_target[f't{target:02d}_{condition}']=stats
            if len(entries)==3:complete.append(stats)
        if complete:overall[condition]={m:mean_std([r[m]['mean'] for r in complete]) for m in ['test_accuracy','test_macro_f1']}
        if mode!='native':
            diffs=[]
            for target in range(1,6):
                pairs=[(by_key[(target,s,condition)],by_key[(target,s,model+'_native')])
                       for s in [10,11,12] if (target,s,condition) in by_key and (target,s,model+'_native') in by_key]
                if pairs:
                    stats={m:mean_std([a[m]-b[m] for a,b in pairs]) for m in ['test_accuracy','test_macro_f1']}
                    paired[f't{target:02d}_{condition}_minus_native']=stats
                    if len(pairs)==3:diffs.append(stats)
            if diffs:paired[condition+'_minus_native_equal_target_means']={m:mean_std([r[m]['mean'] for r in diffs]) for m in ['test_accuracy','test_macro_f1']}
    # Direct-time ablation without either embedding channel carrying real deltas.
    direct={}
    for target in range(1,6):
        pairs=[(by_key[(target,s,'cfc_no_embedding')],by_key[(target,s,'cfc_no_embedding_constant')])
            for s in [10,11,12] if (target,s,'cfc_no_embedding') in by_key and (target,s,'cfc_no_embedding_constant') in by_key]
        if pairs:direct[str(target)]={m:mean_std([a[m]-b[m] for a,b in pairs]) for m in ['test_accuracy','test_macro_f1']}
    base.save(OUT/'summary.json',dict(completed=len(results),planned=len(jobs),results=results,
        per_target=per_target,overall_equal_target_weight=overall,control_minus_native=paired,
        cfc_real_minus_constant_without_embedding=direct,
        note='Partial until completed; overall means weight each completed target equally; std across target means differs from seed std.'))
    return len(results)


def worker(job):
    base.OUT=Path(job['output'])
    base.run(job['model'],readout='mean',pt_lr=.001 if job['model']=='gru' else .0001,
        pt_weight_decay=.01 if job['model']=='gru' else .001,run_name=job['run_name'],
        baseline_config=native_dir(job['target'],job['seed'],'gru')/'config.json',
        seed=job['seed'],splits_override=job['split'],time_mode=job['time_mode'])


def queue(jobs):
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=[]
    for index,job in enumerate(jobs):
        if (location(job)/'results.json').exists():continue
        if (OUT/'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs',next_job=job['id'],completed=aggregate(jobs));return
        folder=location(job)
        if (folder/'metrics.jsonl').exists():
            failures.append(dict(job=job['id'],reason='Unfinished run; refusing overwrite'));continue
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_job=job['id']);return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',job=job['id'],free_mib=free);time.sleep(15)
        log_path=OUT/'logs'/(job['id']+'.log');log_path.parent.mkdir(exist_ok=True)
        with log_path.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--job',job['id']],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',job=job['id'],job_number=index+1,planned=len(jobs),child_pid=child.pid,
                completed=aggregate(jobs),log=str(log_path))
            code=child.wait()
        if code:failures.append(dict(job=job['id'],exit_code=code,log=str(log_path)))
        base.save(OUT/'failures.json',failures);aggregate(jobs)
    status('completed_with_failures' if failures else 'completed',completed=aggregate(jobs),failures=failures)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--job')
    args=parser.parse_args()
    try:
        if args.job:
            jobs=json.loads((OUT/'protocol.json').read_text())['jobs']
            job=next(j for j in jobs if j['id']==args.job);worker(job)
        else:
            jobs=prepare()
            if args.prepare_only:print(json.dumps(dict(planned=len(jobs),reused=sum('reuse' in j for j in jobs),new=sum('reuse' not in j for j in jobs),available=aggregate(jobs))))
            else:queue(jobs)
    except Exception as error:
        import traceback
        if args.job and 'job' in globals():base.save(location(job)/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
