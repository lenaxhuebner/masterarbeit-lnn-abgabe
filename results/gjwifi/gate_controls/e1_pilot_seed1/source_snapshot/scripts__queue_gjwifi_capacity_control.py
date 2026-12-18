"""Matched-budget GJWiFi size control: LSTM128, LSTM63 and CfC128."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
import evaluate_gjwifi_packet_loss as evaluation
from src.training.evaluate import evaluate
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib

OUT=ROOT/'results/gjwifi/capacity_control/e1_pilot_three_seeds'
SUBJECTS=[3,4,10]
FACTORS=[.3,1.,3.]
VARIANTS={'lstm128':('lstm',128,94055),'lstm63':('lstm',63,33930),'cfc128':('cfc',128,34215)}
RATES=[0.,.3,.5]
MASK_SEEDS=[1,2,3,4,5]

def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(stage,**kw):save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kw))
def factor_name(f):return str(f).replace('.','p')
def search_folder(mode,factor,subject):return OUT/f'search/{mode}/factor_{factor_name(factor)}/subject_{subject:02d}'
def final_folder(mode,seed,subject):return OUT/f'final/{mode}/seed_{seed}/subject_{subject:02d}'

def find_summary(folder,model,seed):
    matches=list(folder.glob(f'{model}_seed{seed}_*_summary.json'))
    assert len(matches)==1,(folder,len(matches))
    return matches[0]

def settings(mode,factor,seed,subject,folder):
    model,hidden,_=VARIANTS[mode]
    cfg=read(ROOT/f'configs/gjwifi/e1_mlp_{model}_t04_loso_seed1_settings.json')
    cfg.update(hidden_size=hidden,learning_rate=.0015*factor,seeds=[seed],evaluate_test=False,
        dataset_path=f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{subject:02d}.csv',
        results_dir=str(folder))
    return cfg

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return read(OUT/'plan.json')
    jobs=[];references=[]
    for mode,(model,hidden,count) in VARIANTS.items():
        for factor in FACTORS:
            for subject in SUBJECTS:
                folder=search_folder(mode,factor,subject)
                cfg=settings(mode,factor,1,subject,folder)
                config_path=OUT/'configs'/f'search_{mode}_f{factor_name(factor)}_s{subject:02d}.json'
                save(config_path,cfg)
                job=dict(mode=mode,factor=factor,seed=1,subject=subject,folder=str(folder),config=str(config_path),action='train')
                if mode!='lstm63' and factor==1.:
                    p,s=evaluation._single_summary(ROOT/evaluation.DEFAULT_RUN_ROOT/evaluation.MODEL_DIRS[model],model,subject)
                    for key in ['learning_rate','hidden_size','batch_size','epochs','early_stopping_patience','weight_decay','lstm_aggregation']:
                        assert s[key]==cfg[key],(key,s.get(key),cfg[key])
                    assert s['dataset_metadata']['normalization_mode']=='recording_minmax'
                    assert s['dataset_metadata']['packet_loss_rate']==0
                    assert int(s['seed'])==1 and s['checkpoint_selection_metric']=='validation_loss'
                    assert Path(s['checkpoint_path']).exists()
                    job.update(action='reuse',source_summary=str(p),summary_sha256=sha(p),checkpoint_sha256=sha(s['checkpoint_path']))
                    references.append(job)
                jobs.append(job)
    files=[Path(__file__).resolve(),ROOT/'src/experiments/runner.py',ROOT/'src/experiments/gjwifi/run.py',
        ROOT/'src/models/lstm.py',ROOT/'src/models/cfc.py',ROOT/'src/data/gjwifi/dataset.py',
        ROOT/'scripts/evaluate_gjwifi_packet_loss.py']
    files=[p for p in files if p.exists()]
    plan=dict(subjects=SUBJECTS,seeds=[1,2,3],variants=VARIANTS,search_factors=FACTORS,
        base_learning_rate=.0015,search_jobs=jobs,new_search_trainings=21,new_repeat_trainings=18,
        training='At most100 epochs, early stopping patience15 by validation loss; same AdamW/weight decay0, batch64, encoder90->64->32, GELU/dropout.1 and aggregation as t04. No loss augmentation.',
        selection='For each model choose one factor by minimum equally weighted mean of validation loss over subjects3/4/10 at seed1. Lock all choices before new test evaluation. Repeat seeds2/3 with selected factor; same candidate budget3 for every variant.',
        evaluation=dict(rates=RATES,loss_models=['iid','burst'],burst_length=8,mask_seeds=MASK_SEEDS,
            timing='Preserve elapsed gaps, identical masks across all models/training seeds; no retraining or retuning after tests'),
        reuse='Reuse six earlier factor1 seed1 trainings without inspecting test metrics; exploratory tests already known. Other search runs withhold test evaluation.',
        limitations='Three pilot persons deliberately selected from earlier difficulty, not representative population sample. One shared factor per architecture selected on these validation splits. Size matching changes state/output feature dimensions. Models not equal compute.',
        sha256={str(p.relative_to(ROOT)):sha(p) for p in files})
    for t in SUBJECTS:
        p=ROOT/f'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_{t:02d}.csv'
        plan['sha256'][str(p.relative_to(ROOT))]=sha(p)
    save(OUT/'plan.json',plan)
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in files:shutil.copy2(p,snap/(str(p.relative_to(ROOT)).replace('/','__')))
    return plan

def training_worker(config):
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.28);torch.set_num_threads(4)
    sys.argv=['gjwifi.run',str(config)]
    runpy.run_module('src.experiments.gjwifi.run',run_name='__main__')

def launch(args,job,label):
    while free_gpu_mib()<2048:
        status('waiting_for_gpu_memory',job=job);time.sleep(15)
        if (OUT/'STOP_AFTER_CURRENT').exists():return False
    if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
    if (OUT/'STOP_AFTER_CURRENT').exists():return False
    log=OUT/(label+'.log')
    with log.open('a') as f:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())]+args,
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status('running',job=job,child_pid=child.pid,log=str(log))
        print(json.dumps(dict(event='started',label=label,job=job)),flush=True)
        code=child.wait()
    if code:raise RuntimeError(f'Job failed ({code}): {log}')
    print(json.dumps(dict(event='completed',label=label)),flush=True)
    return True

def choose(plan):
    candidates=[]
    for mode,(model,_,_) in VARIANTS.items():
        for factor in FACTORS:
            entries=[]
            for subject in SUBJECTS:
                p=find_summary(search_folder(mode,factor,subject),model,1);s=read(p)
                entries.append(dict(subject=subject,summary=str(p),validation_loss=s['validation_loss_at_selected_checkpoint']))
            candidates.append(dict(mode=mode,factor=factor,mean_validation_loss=float(np.mean([x['validation_loss'] for x in entries])),entries=entries))
    selected={m:min([r for r in candidates if r['mode']==m],key=lambda r:(r['mean_validation_loss'],r['factor'])) for m in VARIANTS}
    save(OUT/'selection.json',dict(locked_before_new_tests=True,candidates=candidates,selected=selected))
    return selected

def evaluate_subject(mode,seed,subject):
    choice=read(OUT/'selection.json');assert choice['locked_before_new_tests']
    model_name=VARIANTS[mode][0];factor=choice['selected'][mode]['factor']
    folder=search_folder(mode,factor,subject) if seed==1 else final_folder(mode,seed,subject)
    summary=read(find_summary(folder,model_name,seed))
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.28)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda');model=evaluation._build_model(summary,device)
    results=[]
    for loss in ['iid','burst']:
        for rate in RATES:
            for mask in ([0] if rate==0 else MASK_SEEDS):
                loader,n,remaining=evaluation._test_loader(summary,rate=rate,loss_seed=mask,loss_model=loss,time_mode='preserve')
                metrics=evaluate(model,loader,nn.CrossEntropyLoss(),device)
                if rate==0 and summary.get('test_f1_macro') is not None:
                    assert np.isclose(metrics['f1_macro'],summary['test_f1_macro'],atol=1e-8,rtol=0)
                results.append(dict(mode=mode,training_seed=seed,subject=subject,loss_model=loss,rate=rate,mask_seed=mask,
                    test_samples=n,remaining_fraction=remaining,**metrics))
    save(OUT/f'evaluation/{mode}/seed_{seed}/subject_{subject:02d}.json',dict(results=results,source_checkpoint=summary['checkpoint_path']))

def aggregate():
    rows=[]
    for p in (OUT/'evaluation').glob('*/seed_*/subject_*.json'):rows+=read(p)['results']
    groups=[]
    for mode in VARIANTS:
        for loss in ['iid','burst']:
            for rate in RATES:
                persons=[]
                for t in SUBJECTS:
                    seeds=[]
                    for seed in [1,2,3]:
                        a=[r for r in rows if (r['mode'],r['subject'],r['training_seed'],r['loss_model'],r['rate'])==(mode,t,seed,loss,rate)]
                        if len(a)==(1 if rate==0 else 5):seeds.append({k:float(np.mean([r[k] for r in a])) for k in ['accuracy','f1_macro']})
                    if len(seeds)==3:persons.append({k:float(np.mean([r[k] for r in seeds])) for k in ['accuracy','f1_macro']})
                if persons:groups.append(dict(mode=mode,loss_model=loss,rate=rate,subjects=len(persons),**{k:float(np.mean([r[k] for r in persons])) for k in ['accuracy','f1_macro']}))
    save(OUT/'results_summary.json',dict(completed_evaluations=len(list((OUT/'evaluation').glob('*/seed_*/subject_*.json'))),planned_evaluations=27,groups=groups,results=rows,
        averaging='Mask means within person/training-seed; seed means within person; equal mean over persons. Preliminary groups only include complete3-seed persons.'))
    evaluation._write_csv(OUT/'results_summary.csv',groups)

def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=prepare()
    if prepare_only:print(json.dumps(dict(new_trainings=39,reused=6)));return
    assert not (OUT/'queue_status.json').exists(),'Inspect queue before restart'
    started=time.monotonic();completed=0
    for i,j in enumerate(plan['search_jobs']):
        if j['action']=='reuse':
            assert sha(j['source_summary'])==j['summary_sha256'];s=read(j['source_summary']);assert sha(s['checkpoint_path'])==j['checkpoint_sha256']
            dest=Path(j['folder']);dest.mkdir(parents=True,exist_ok=True);shutil.copy2(j['source_summary'],dest/Path(j['source_summary']).name)
            continue
        if not launch(['--train',j['config']],j,f'search_{i:02d}'):status('stopped_between_jobs');return
        completed+=1
    selected=choose(plan)
    for seed in [2,3]:
        for mode in VARIANTS:
            for t in SUBJECTS:
                folder=final_folder(mode,seed,t);cfg=settings(mode,selected[mode]['factor'],seed,t,folder)
                path=OUT/'configs'/f'final_{mode}_seed_{seed}_subject_{t:02d}.json';save(path,cfg)
                if not launch(['--train',str(path)],dict(mode=mode,seed=seed,subject=t),f'final_{mode}_{seed}_{t}'):status('stopped_between_jobs');return
                completed+=1
    for mode in VARIANTS:
        for seed in [1,2,3]:
            for t in SUBJECTS:
                if not launch(['--evaluate',mode,str(seed),str(t)],dict(mode=mode,seed=seed,subject=t),f'evaluate_{mode}_{seed}_{t}'):status('stopped_between_jobs');return
                aggregate()
    status('completed',new_trainings=completed,reused_trainings=6,elapsed_seconds=time.monotonic()-started)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare-only',action='store_true');p.add_argument('--train');p.add_argument('--evaluate',nargs=3);a=p.parse_args()
    try:
        if a.train:training_worker(a.train)
        elif a.evaluate:evaluate_subject(a.evaluate[0],int(a.evaluate[1]),int(a.evaluate[2]))
        else:main(a.prepare_only)
    except Exception as error:
        if not a.train and not a.evaluate:status('failed',error=repr(error))
        raise
