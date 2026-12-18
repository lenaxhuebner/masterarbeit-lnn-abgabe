"""Prespecified sign-only amplitude-change pilot: matched real/constant-time CfC."""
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
OUT=ROOT/'results/nfs_fi/sign_differences_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
OLD=ROOT/'results/nfs_fi/amplitude_differences_target1_seed10'
CASES=[('cfc_real','no_embedding'),('cfc_constant','no_embedding_constant')]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def worker(name):
    _,mode=next(c for c in CASES if c[0]==name)
    base.OUT=OUT
    baseline=(OLD/'cfc_real/config.json' if name=='cfc_real' else OUT/'cfc_real/config.json')
    base.run('cfc',readout='mean',pt_lr=.0001,pt_weight_decay=.001,run_name=name,
        baseline_config=baseline,seed=10,splits_override=SPLIT,time_mode=mode,
        feature_mode='amplitude_difference_sign')


def summarize():
    results={}
    for name,_ in CASES:
        folder=OUT/name
        if not (folder/'results.json').exists():continue
        history=json.loads((folder/'history.json').read_text())
        results[name]=dict(test=json.loads((folder/'results.json').read_text()),
            pretraining=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss']))
    combined=dict(results=results,completed=len(results),planned=2,
        scope='Sign-only amplitude changes; target1/seed10; identical initialized CfC models; fixed50/200 budgets',
        caveat='Exploratory, previously inspected test, one target/seed. Sign changes retain ordering/channel patterns, may amplify measurement noise; no guaranteed time advantage.')
    if len(results)==2:
        combined['real_minus_constant']={k:results['cfc_real']['test'][k]-results['cfc_constant']['test'][k]
            for k in ['test_accuracy','test_macro_f1']}
    base.save(OUT/'comparison.json',combined)


def main(name):
    OUT.mkdir(parents=True,exist_ok=True)
    if name:worker(name);return
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing experiment')
    base.save(OUT/'protocol.json',dict(target=1,seed=10,cases=CASES,pt_epochs=50,ft_epochs=200,
        features='sign(A_t-A_previous),117 subcarriers plus zero dummy channel118',
        threshold=0,threshold_tuning=False,first_vector=0,
        excluded='Amplitude magnitude, difference magnitude, RSSI, phase,16-time-embedding, extra GRU time channel',
        unchanged='Activity labels, sample IDs, packet counts, native timestamps, fixed split',
        padding='-1 outside valid lengths; genuine -1 sign values are valid packets and never padding-inferred',
        time='True direct deltas versus mean positive source-training delta; first and padding0',
        architecture='118->128->64 MLP, CfC64, backbone128, mean pooling, original projection/classifier',
        pt=dict(lr=.0001,weight_decay=.001),ft=dict(mlp_lr=.003,temporal_lr=.0009,weight_decay=.001,replay_per_class=60),
        augmentation=False,selection='Minimum respective validation loss; target test after FT checkpoint selection',
        initial_weights='Full-state and shared-state hashes must match between real and constant models',
        limitations='One target/seed, explored test, original preprocessing, sign may magnify noise. Difference need not become larger.'))
    started=time.monotonic()
    for case,_ in CASES:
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
        if case=='cfc_constant':
            current=json.loads((OUT/case/'config.json').read_text())
            reference=json.loads((OUT/'cfc_real/config.json').read_text())
            for key in ['full_initial_sha256','common_initial_sha256','splits_sha256','feature_control',
                'parameter_count','pt_epochs','ft_epochs','pt_lr','pt_weight_decay','ft_mlp_lr','ft_temporal_lr','ft_weight_decay','seed']:
                assert current[key]==reference[key],key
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
