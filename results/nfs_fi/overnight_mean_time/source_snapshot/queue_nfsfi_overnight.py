"""Five-target, three-seed mean-readout study followed by paired time controls."""
import argparse
import collections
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
OUT=ROOT/'results/nfs_fi/overnight_mean_time'
OLD=ROOT/'results/nfs_fi/readout_comparison_seed10'
SEEDS=[10,11,12]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def validate_split(splits,target,lookup):
    ids={k:{r['id'] for r in v} for k,v in splits.items()}
    for name,rows in splits.items():
        assert len(ids[name])==len(rows)
        assert set(r['label'] for r in rows)==set(range(10)),(target,name)
        for r in rows:
            ref=lookup[r['id']]
            assert ref['label']==r['label'] and ref['sha256']==r['sha256']
            assert (ref['domain']==target)==name.startswith('target_')
    for a,b in [('source_train','source_val'),('target_train','target_val'),
                ('target_train','target_test'),('target_val','target_test')]:assert not ids[a]&ids[b]
    assert ids['replay']<=ids['source_train']
    assert ids['source_train']|ids['source_val']=={r['id'] for r in lookup.values() if r['domain']!=target}
    assert ids['target_train']|ids['target_val']|ids['target_test']=={r['id'] for r in lookup.values() if r['domain']==target}
    assert collections.Counter(r['label'] for r in splits['replay'])==dict.fromkeys(range(10),60)


def make_split(rows,target):
    if target==1:
        return json.loads((ROOT/'results/nfs_fi/validation_gru_cfc_seed10/splits.json').read_text())
    rng=np.random.default_rng(20261027+target)
    split={k:[] for k in ['source_train','source_val','replay','target_train','target_val','target_test']}
    for domain in range(1,6):
        for label in range(10):
            candidates=[r for r in rows if r['domain']==domain and r['label']==label]
            candidates=[candidates[i] for i in rng.permutation(len(candidates))]
            if domain==target:
                # Preserve at least half of each class for testing in small domains.
                pool=min(30,len(candidates)//2)
                nval=max(1,int(np.ceil(.2*pool)))
                assert pool-nval>=1 and len(candidates)-pool>=1
                split['target_train']+=candidates[:pool-nval]
                split['target_val']+=candidates[pool-nval:pool]
                split['target_test']+=candidates[pool:]
            else:
                nval=max(1,int(np.ceil(.1*len(candidates))))
                split['source_val']+=candidates[:nval]
                split['source_train']+=candidates[nval:]
    for label in range(10):
        candidates=[r for r in split['source_train'] if r['label']==label]
        assert len(candidates)>=60
        split['replay'] += [candidates[i] for i in rng.permutation(len(candidates))[:60]]
    return split


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=json.loads((base.REFERENCE/'loaded_samples.json').read_text())
    lookup={r['id']:r for r in rows}
    reports={}
    for target in range(1,6):
        split=make_split(rows,target)
        validate_split(split,target,lookup)
        path=OUT/f'target_{target:02d}'/'splits.json'
        if path.exists():assert json.loads(path.read_text())==split
        else:base.save(path,split)
        reports[str(target)]={name:dict(samples=len(records),per_class=dict(sorted(collections.Counter(r['label'] for r in records).items()))) for name,records in split.items()}
    jobs=[]
    for target in range(1,6):
        for seed in SEEDS:
            for kind in ['gru','cfc']:
                directory=OUT/f'target_{target:02d}'/f'seed_{seed}'
                job=dict(id=f't{target:02d}_s{seed}_{kind}_native',target=target,seed=seed,
                    model=kind,time_mode='native',run_name=kind,output=str(directory),
                    split=str(OUT/f'target_{target:02d}/splits.json'))
                if target==1 and seed==10:
                    job['reuse']=str(OLD/(kind+'_mean'))
                jobs.append(job)
    for seed in SEEDS:
        for mode in ['constant_cell','constant_all']:
            jobs.append(dict(id=f't01_s{seed}_cfc_{mode}',target=1,seed=seed,model='cfc',
                time_mode=mode,run_name='cfc_'+mode,
                output=str(OUT/'target_01'/f'seed_{seed}'),split=str(OUT/'target_01/splits.json')))
    protocol=dict(targets=list(range(1,6)),seeds=SEEDS,readout='mean',pt_epochs=50,ft_epochs=200,
        source_split='Per source domain/class ~90/10; fixed across models/seeds',
        target_split='Up to30 adaptation-pool examples/class; ~80/20 train/validation; at least half retained for test in small classes',
        target1='Exact existing split retained, including sample order; seed10 GRU/CfC reused after compatibility checks',
        split_seed='20261027+target for new target splits; target1 prior canonical split',
        pt_gru=dict(learning_rate=.001,weight_decay=.01),pt_cfc=dict(learning_rate=.0001,weight_decay=.001),
        ft=dict(mlp_lr=.003,temporal_lr=.0009,weight_decay=.001,replay_per_class=60),
        time_controls=dict(target=1,seeds=SEEDS,
            native='True deltas + original16 time features',
            constant_cell='Source-training mean positive delta in cell; original16 time features',
            constant_all='Same constant in cell and all16 regenerated time features',first_delta=0,padding_delta=0),
        selection='Minimum validation loss within each fixed training budget; target test evaluated after FT checkpoint selection',
        limitations=['Exploratory previously inspected target1 test','Official normalization before split retained',
            'Domains1-5 do not cover all environments','Small Domain4 classes and unequal target support',
            'CfC additionally receives direct deltas; model-specific PT hyperparameters and search budgets'],jobs=jobs)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:base.save(path,protocol)
    base.save(OUT/'split_counts.json',reports)
    # Verify reuse semantically; retain original checkpoints and predictions in place.
    for job in jobs:
        if 'reuse' not in job:continue
        previous=Path(job['reuse'])
        cfg=json.loads((previous/'config.json').read_text())
        result=json.loads((previous/'results.json').read_text())
        assert cfg['seed']==10 and cfg['readout']=='mean'
        assert cfg['pt_lr']==(.001 if job['model']=='gru' else .0001)
        assert cfg['pt_weight_decay']==(.01 if job['model']=='gru' else .001)
        assert result['completed_pt_epochs']==50 and result['completed_ft_epochs']==200
        assert json.loads((OLD/'splits.json').read_text())==json.loads(Path(job['split']).read_text())
        base.save(Path(job['output'])/job['run_name']/'reused_from.json',dict(path=str(previous),checks='Split, seed, readout, PT settings and completed budgets match'))
    return jobs


def location(job):
    return Path(job.get('reuse',str(Path(job['output'])/job['run_name'])))


def aggregate(jobs):
    finished=[]
    for job in jobs:
        path=location(job)/'results.json'
        if path.exists():
            history=json.loads((location(job)/'history.json').read_text())
            pt=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss'])
            finished.append(dict(job=job,result=json.loads(path.read_text()),selected_pretraining=pt))
    per_target={}
    for target in range(1,6):
        for kind in ['gru','cfc']:
            values=[x for x in finished if x['job']['target']==target and x['job']['model']==kind and x['job']['time_mode']=='native']
            if not values:continue
            per_target[f't{target:02d}_{kind}']=dict(n=len(values),**{
                metric:dict(mean=float(np.mean([x['result'][metric] for x in values])),
                    sample_std=float(np.std([x['result'][metric] for x in values],ddof=1)) if len(values)>1 else None)
                for metric in ['test_accuracy','test_macro_f1']})
    overall={}
    for kind in ['gru','cfc']:
        complete=[v for k,v in per_target.items() if k.endswith('_'+kind) and v['n']==3]
        if complete:overall[kind]=dict(targets=len(complete),**{
            metric:dict(mean_of_target_means=float(np.mean([x[metric]['mean'] for x in complete])),
                sample_std_across_target_means=float(np.std([x[metric]['mean'] for x in complete],ddof=1)) if len(complete)>1 else None)
            for metric in ['test_accuracy','test_macro_f1']})
    paired=[]
    by_id={x['job']['id']:x for x in finished}
    for seed in SEEDS:
        native=by_id.get(f't01_s{seed}_cfc_native')
        if not native:continue
        for mode in ['constant_cell','constant_all']:
            control=by_id.get(f't01_s{seed}_cfc_{mode}')
            if control:paired.append(dict(seed=seed,control=mode,**{
                m:control['result'][m]-native['result'][m] for m in ['test_accuracy','test_macro_f1']}))
    time_summary={}
    for mode in ['constant_cell','constant_all']:
        values=[x for x in paired if x['control']==mode]
        if values:time_summary[mode]=dict(n=len(values),**{
            m:dict(mean_difference=float(np.mean([x[m] for x in values])),
                sample_std=float(np.std([x[m] for x in values],ddof=1)) if len(values)>1 else None)
            for m in ['test_accuracy','test_macro_f1']})
    base.save(OUT/'summary.json',dict(completed=len(finished),planned=len(jobs),results=finished,
        per_target=per_target,overall_equal_target_weight=overall,time_control_minus_native=paired,
        time_control_paired_summary=time_summary,
        note='Partial until all jobs completed; target means weighted equally, not pooled by number of test samples.'))
    return len(finished)


def worker(job):
    base.OUT=Path(job['output'])
    baseline=(OLD/'gru_mean/config.json' if job['target']==1 and job['seed']==10
              else base.OUT/'gru/config.json')
    base.run(job['model'],readout='mean',pt_lr=.001 if job['model']=='gru' else .0001,
        pt_weight_decay=.01 if job['model']=='gru' else .001,run_name=job['run_name'],
        baseline_config=baseline,seed=job['seed'],splits_override=job['split'],time_mode=job['time_mode'])


def queue(jobs):
    # Prevent concurrent queue instances; lock released automatically on exit.
    lock=(OUT/'queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    failures=[]
    for index,job in enumerate(jobs):
        if (location(job)/'results.json').exists():continue
        if (OUT/'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs',next_job=job['id'],completed=aggregate(jobs))
            return
        if job['model']=='cfc':
            cfg=(OLD/'gru_mean/config.json' if job['target']==1 and job['seed']==10
                 else Path(job['output'])/'gru/config.json')
            if not cfg.exists():
                failures.append(dict(job=job['id'],reason='Missing paired GRU config'))
                continue
        run_dir=Path(job['output'])/job['run_name']
        if (run_dir/'metrics.jsonl').exists():
            failures.append(dict(job=job['id'],reason='Existing unfinished run; refusing overwrite'))
            continue
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():
                status('stopped_between_runs',next_job=job['id'],completed=aggregate(jobs))
                return
            if shutil.disk_usage(ROOT).free<1024**3:
                raise RuntimeError('Less than 1 GiB disk reserve; stopping before next job')
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                '--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',job=job['id'],free_mib=free)
            time.sleep(15)
        log_path=OUT/'logs'/(job['id']+'.log')
        log_path.parent.mkdir(exist_ok=True)
        with log_path.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--job',job['id']],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',job=job['id'],job_number=index+1,planned=len(jobs),
                child_pid=child.pid,completed=aggregate(jobs),log=str(log_path))
            code=child.wait()
        if code:failures.append(dict(job=job['id'],exit_code=code,log=str(log_path)))
        base.save(OUT/'failures.json',failures)
        aggregate(jobs)
    status('completed_with_failures' if failures else 'completed',completed=aggregate(jobs),failures=failures)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--job')
    args=parser.parse_args()
    try:
        if args.job:
            jobs=json.loads((OUT/'protocol.json').read_text())['jobs']
            job=next(j for j in jobs if j['id']==args.job)
            worker(job)
        else:
            jobs=prepare()
            if args.prepare_only:
                print(json.dumps(dict(jobs=len(jobs),reused=sum('reuse' in j for j in jobs))))
            else:queue(jobs)
    except Exception as error:
        import traceback
        if args.job:
            if 'job' in globals():base.save(Path(job['output'])/job['run_name']/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc()
        sys.exit(1)
