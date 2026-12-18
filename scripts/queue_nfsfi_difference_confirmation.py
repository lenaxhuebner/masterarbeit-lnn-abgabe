"""Repeat the unchanged amplitude-difference protocol with seeds 11/12."""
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
sys.path.insert(0,str(base.ROOT))
from src.experiments.nfsfi_confirmation_results import summarize_confirmation_runs

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/amplitude_difference_confirmation_target1'
OLD=ROOT/'results/nfs_fi/amplitude_differences_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
CASES=[('gru_no_time','gru','no_embedding'),('cfc_real','cfc','no_embedding'),
       ('cfc_constant','cfc','no_embedding_constant')]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def folder(seed,name):return OLD/name if seed==10 else OUT/f'seed_{seed}'/name


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    original_split=json.loads((OLD/'splits.json').read_text())
    assert original_split==json.loads(SPLIT.read_text())
    for name,kind,mode in CASES:
        cfg=json.loads((OLD/name/'config.json').read_text())
        result=json.loads((OLD/name/'results.json').read_text())
        assert cfg['seed']==10 and cfg['model']==kind and cfg['readout']=='mean'
        assert cfg['feature_control']['mode']=='amplitude_difference'
        assert cfg['feature_control']['input_size']==118 and cfg['timing_control']['mode']==mode
        assert result['completed_pt_epochs']==50 and result['completed_ft_epochs']==200
        assert cfg['pt_lr']==(.001 if kind=='gru' else .0001)
        assert cfg['pt_weight_decay']==(.01 if kind=='gru' else .001)
    protocol=dict(target=1,seeds=[10,11,12],reused_seed10=str(OLD),new_seeds=[11,12],cases=[list(c) for c in CASES],
        feature_mode='amplitude_difference',input_size=118,
        transformation='117 adjacent amplitude differences, first vector zero, plus matched zero channel; no zscore or division by delta',
        pt_epochs=50,ft_epochs=200,readout='mean',split=str(SPLIT),
        hyperparameters='Exactly prior model-specific PT and shared FT settings; no new search',
        selection='Minimum source-validation loss then minimum target-validation loss, test after FT selection',
        primary_comparison='Paired CfC real minus constant across same seeds',
        limitations='Still one target; exploratory test, official preprocessing, known exploratory test; GRU without time is the main architecture baseline; time-input GRU excluded')
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:base.save(path,protocol)


def aggregate():
    return summarize_confirmation_runs(OUT,CASES,folder,base.save)


def worker(seed,name):
    _,kind,mode=next(c for c in CASES if c[0]==name)
    base.OUT=OUT/f'seed_{seed}'
    base.run(kind,readout='mean',pt_lr=.001 if kind=='gru' else .0001,
        pt_weight_decay=.01 if kind=='gru' else .001,run_name=name,
        baseline_config=base.OUT/'gru_no_time/config.json',seed=seed,splits_override=SPLIT,
        time_mode=mode,feature_mode='amplitude_difference')


def main(seed,name):
    if name:worker(seed,name);return
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();aggregate();started=time.monotonic()
    for seed in [11,12]:
        for name,_,_ in CASES:
            if (folder(seed,name)/'results.json').exists():continue
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_seed=seed,next_case=name);return
            if (folder(seed,name)/'metrics.jsonl').exists():raise RuntimeError('Refusing unfinished existing run')
            while True:
                if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if free>=3072:break
                if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs');return
                status('waiting_for_gpu_memory',seed=seed,case=name,free_mib=free);time.sleep(15)
            log_path=OUT/f'seed_{seed}_{name}.log'
            with log_path.open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--seed',str(seed),'--case',name],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                status('running',seed=seed,case=name,child_pid=child.pid,completed=aggregate(),log=str(log_path))
                code=child.wait()
            if code:raise RuntimeError(f'{seed}/{name} failed: exit{code}')
            if name=='cfc_constant':
                cfg=json.loads((folder(seed,name)/'config.json').read_text())
                ref=json.loads((folder(seed,'cfc_real')/'config.json').read_text())
                for key in ['full_initial_sha256','common_initial_sha256','splits_sha256','feature_control',
                    'parameter_count','pt_epochs','ft_epochs','pt_lr','pt_weight_decay','ft_mlp_lr','ft_temporal_lr','ft_weight_decay']:
                    assert cfg[key]==ref[key],key
            aggregate()
    status('completed',completed=aggregate(),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[11,12]);parser.add_argument('--case',choices=[c[0] for c in CASES])
    args=parser.parse_args()
    try:main(args.seed,args.case)
    except Exception as error:
        import traceback
        if args.case:base.save(folder(args.seed,args.case)/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
