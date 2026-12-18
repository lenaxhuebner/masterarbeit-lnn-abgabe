"""Amplitude-difference pilot: GRU without/with delta input and direct-time CfC."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/amplitude_differences_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
CASES=[('gru_no_time','gru','amplitude_difference'),
       ('gru_with_time','gru','amplitude_difference_dt'),
       ('cfc_real','cfc','amplitude_difference')]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def worker(name):
    _,kind,feature_mode=next(c for c in CASES if c[0]==name)
    base.OUT=OUT
    base.run(kind,readout='mean',pt_lr=.001 if kind=='gru' else .0001,
        pt_weight_decay=.01 if kind=='gru' else .001,run_name=name,
        baseline_config=OUT/'gru_no_time/config.json',seed=10,splits_override=SPLIT,
        time_mode='no_embedding',feature_mode=feature_mode)


def summarize():
    results={}
    for name,_,_ in CASES:
        folder=OUT/name
        if not (folder/'results.json').exists():continue
        history=json.loads((folder/'history.json').read_text())
        results[name]=dict(test=json.loads((folder/'results.json').read_text()),
            pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']))
    base.save(OUT/'comparison.json',dict(results=results,completed=len(results),planned=3,
        scope='Target1/seed10; amplitude differences117 plus matched zero/delta channel; mean readout; fixed50PT/200FT',
        caveat='Exploratory one-target/seed, known test, original domain scaling retained; no guarantee of time benefit. GRU no-time/with-time is the matched time-information comparison.'))


def main(name):
    OUT.mkdir(parents=True,exist_ok=True)
    if name:worker(name);return
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing experiment')
    base.save(OUT/'protocol.json',dict(target=1,seed=10,cases=CASES,pt_epochs=50,ft_epochs=200,
        features='117 adjacent amplitude differences, first valid vector zero, plus matched118th channel',
        time_channel='GRU without time and CfC: zero; GRU with time: native delta seconds',
        cfc_direct_time='Native original deltas in seconds, first0, padding0',
        unchanged='Activity labels, original sample IDs, packet counts, timestamp values, fixed split',
        input_exclusions='No RSSI, phase, or16-time-embedding; no zscore, no division by delta, no loss augmentation',
        initialization='Same seed and input dimension for every variant; shared nonrecurrent initial hash checked',
        selection='Minimum respective validation loss; test once after FT checkpoint selection',
        pt_gru=dict(lr=.001,weight_decay=.01),pt_cfc=dict(lr=.0001,weight_decay=.001),
        ft=dict(mlp_lr=.003,temporal_lr=.0009,weight_decay=.001,replay_per_class=60),
        limitations='One target/seed, known exploratory test, official domain scaling retained; GRU/CfC differ in recurrent architecture and PT hyperparameters'))
    started=time.monotonic()
    for case,_,_ in CASES:
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_case=case);return
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',case=case,free_mib=free);time.sleep(15)
        with (OUT/(case+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--case',case],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',case=case,child_pid=child.pid,log=str(OUT/(case+'.log')))
            code=child.wait()
        if code:raise RuntimeError(f'{case} failed: exit{code}')
        current=json.loads((OUT/case/'config.json').read_text())
        reference=json.loads((OUT/'gru_no_time/config.json').read_text())
        assert current['common_initial_sha256']==reference['common_initial_sha256']
        assert current['splits_sha256']==reference['splits_sha256']
        summarize()
    status('completed',elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',choices=[c[0] for c in CASES])
    args=parser.parse_args()
    try:main(args.case)
    except Exception as error:
        import traceback
        if args.case:base.save(OUT/args.case/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
