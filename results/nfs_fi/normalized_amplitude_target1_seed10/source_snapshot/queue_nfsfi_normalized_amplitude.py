"""Label-free per-window amplitude normalization; GRU/CfC real/constant-time pilot."""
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
OUT=ROOT/'results/nfs_fi/normalized_amplitude_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
CASES=[('gru','gru','no_embedding'),('cfc_real','cfc','no_embedding'),
       ('cfc_constant','cfc','no_embedding_constant')]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def worker(name):
    _,kind,mode=next(c for c in CASES if c[0]==name)
    base.OUT=OUT
    base.run(kind,readout='mean',pt_lr=.001 if kind=='gru' else .0001,
        pt_weight_decay=.01 if kind=='gru' else .001,run_name=name,
        baseline_config=OUT/'gru/config.json',seed=10,splits_override=SPLIT,
        time_mode=mode,feature_mode='amplitude_sequence_zscore')


def summary():
    results={}
    for name,_,_ in CASES:
        path=OUT/name
        if not (path/'results.json').exists():continue
        history=json.loads((path/'history.json').read_text())
        results[name]=dict(test=json.loads((path/'results.json').read_text()),
            pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']))
    base.save(OUT/'comparison.json',dict(results=results,completed=len(results),planned=3,
        scope='Target1/seed10, sequence-normalized amplitude117 only, mean readout, fixed50/200 budgets',
        caveat='No label-based normalization. Prior370-feature models are not a matched unnormalized amplitude-only control. No guaranteed benefit of real timing.'))


def main(name):
    OUT.mkdir(parents=True,exist_ok=True)
    if name:worker(name);return
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing experiment')
    base.save(OUT/'protocol.json',dict(target=1,seed=10,cases=CASES,pt_epochs=50,ft_epochs=200,
        features='Only official amplitude-product channels19:136,117 subcarriers',
        normalization='Per valid sequence/subcarrier: subtract own mean, divide by population std; std<=1e-8 -> zero',
        padding='Excluded from statistics; output -1',labels_used=False,
        other_inputs='RSSI/phase/16-time-embedding removed; no packet-loss augmentation',
        architecture='117->128->64 packet MLP, GRU/CfC hidden64, mean pooling, original projection/classifier',
        timing='CfC real versus fixed source-training mean; first/padding delta0; GRU ignores direct deltas',
        split=str(SPLIT),checkpoint_selection='Minimum uncorrupted respective validation loss',
        hyperparameters='Unchanged model-specific PT lr/WD and shared FT settings',
        limitations='One target/seed, known test, official normalization before split retained; offline full-window normalization; no unnormalized amplitude-only reference in this pilot'))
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
        summary()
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
