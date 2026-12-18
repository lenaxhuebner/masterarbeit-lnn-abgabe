"""Paired GRU/CfC training with loss augmentation and matched inference controls."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score,f1_score

import run_nfsfi_validation_comparison as base
from evaluate_nfsfi_packet_loss import keep_indices,retained_deltas

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/packet_loss_training_target1_seed10'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
CLEAN=ROOT/'results/nfs_fi/overnight_no_embedding/seed_10'


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def train(kind):
    base.OUT=OUT
    base.run(kind,readout='mean',pt_lr=.001 if kind=='gru' else .0001,
        pt_weight_decay=.01 if kind=='gru' else .001,seed=10,splits_override=SPLIT,
        baseline_config=OUT/'gru/config.json',time_mode='no_embedding',packet_loss_augmentation=True)


def evaluate():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.4,device=0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    base.OUT=OUT/'evaluation';bundle=base.load_bundle()
    records=json.loads(SPLIT.read_text())['target_test']
    ids=[bundle[4][r['id']] for r in records];truth=np.array([r['label'] for r in records])
    inputs=[bundle[0][i,:bundle[2][i]] for i in ids]
    intervals=[bundle[1][i,:bundle[2][i]] for i in ids]
    models={};configs={};folders={};provenance={}
    for kind in ['gru','cfc']:
        for training,folder in [('clean',CLEAN/kind),('augmented',OUT/kind)]:
            key=kind+'_'+training
            cfg=json.loads((folder/'config.json').read_text());configs[key]=cfg;folders[key]=folder
            model=base.Model(kind,readout='mean').cuda()
            checkpoint=folder/'best_finetuning.pt'
            model.load_state_dict(torch.load(checkpoint,map_location='cuda')['state']);model.eval();models[key]=model
            provenance[key]=dict(path=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    variants=list(models)+['cfc_augmented_constant_input']
    conditions=[('clean',0.,0)]+[(pattern,rate,seed) for rate in [.2,.5,.7,.9]
        for pattern in ['iid','block'] for seed in [101,102,103]]
    rows=[]
    for pattern,rate,seed in conditions:
        status('evaluating',pattern=pattern,rate=rate,mask_seed=seed,completed_metrics=len(rows))
        indices=[keep_indices(len(x),pattern,rate,seed,r['id']) for x,r in zip(inputs,records)]
        offsets=np.r_[0,np.cumsum([len(ix) for ix in indices])]
        flat=np.concatenate(indices).astype(np.int32)
        previous=ROOT/'results/nfs_fi/packet_loss_pilot_seed10'/f't01_{pattern}_{int(rate*100):02d}_m{seed}.npz'
        with np.load(previous) as old:
            np.testing.assert_array_equal(old['retained_indices'],flat)
            np.testing.assert_array_equal(old['retained_offsets'],offsets)
        deltas=[retained_deltas(dt,ix) for dt,ix in zip(intervals,indices)]
        predictions={}
        with torch.no_grad():
            for variant in variants:
                key='cfc_augmented' if variant=='cfc_augmented_constant_input' else variant
                pred=[]
                for offset in range(0,len(records),64):
                    batch=range(offset,min(offset+64,len(records)))
                    lengths=np.array([len(indices[i]) for i in batch],dtype=np.int64)
                    x=np.full((len(lengths),int(lengths.max()),370),-1,dtype=np.float32)
                    dt=np.zeros(x.shape[:2],dtype=np.float32)
                    for j,i in enumerate(batch):
                        n=len(indices[i]);x[j,:n]=inputs[i][indices[i]];x[j,:n,:16]=0
                        if variant=='cfc_augmented_constant_input':dt[j,1:n]=configs[key]['timing_control']['constant_seconds']
                        else:dt[j,:n]=deltas[i]
                    logits=models[key](torch.from_numpy(x).cuda(),torch.from_numpy(dt).cuda(),torch.from_numpy(lengths).cuda())
                    assert torch.isfinite(logits).all()
                    pred.append(logits.argmax(1).cpu().numpy())
                pred=np.concatenate(pred);predictions[variant]=pred
                if pattern=='clean' and variant!='cfc_augmented_constant_input':
                    with np.load(folders[key]/'test_predictions.npz') as expected:
                        np.testing.assert_array_equal(pred,expected['y_pred'])
                row=dict(variant=variant,pattern=pattern,rate=rate,mask_seed=seed,
                    accuracy=float(accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro')),
                    actual_loss=1-len(flat)/sum(len(x) for x in inputs))
                rows.append(row)
        np.savez_compressed(OUT/'evaluation'/f'{pattern}_{int(rate*100):02d}_m{seed}.npz',y_true=truth,
            sample_ids=np.array([r['id'] for r in records]),**predictions)
        base.save(OUT/'evaluation/results.json',rows)
        print('EVAL',pattern,rate,seed,json.dumps({k:float(accuracy_score(truth,p)) for k,p in predictions.items()}),flush=True)
    groups={}
    for variant in variants:
        for pattern,rate,_ in conditions:
            values=[r for r in rows if r['variant']==variant and r['pattern']==pattern and r['rate']==rate]
            groups[f'{variant}_{pattern}_{rate}']=dict(n=len(values),accuracy=float(np.mean([r['accuracy'] for r in values])),
                macro_f1=float(np.mean([r['macro_f1'] for r in values])),
                mask_accuracy_std=float(np.std([r['accuracy'] for r in values],ddof=1)) if len(values)>1 else None)
    base.save(OUT/'comparison.json',dict(target=1,training_seed=10,results=rows,groups=groups,
        checkpoints=provenance,note='Matched original masks; one target/training seed. Clean validation selects checkpoints. Test remains exploratory.'))


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing queue')
    base.save(OUT/'protocol.json',dict(target=1,seed=10,pt_epochs=50,ft_epochs=200,
        models=['gru','cfc'],readout='mean',embedding='All16 channels zero',
        augmentation=dict(rates=[0,.2,.5,.7],rate_sampling='Uniform per sample/epoch',
            patterns=['iid','block'],pattern_sampling='Equal probability',
            source_train=True,target_train=True,replay=True,validation=False,test=False,
            masks='Deterministic sample/phase/epoch; equality checked against GRU at each CfC epoch',
            endpoints='First and last retained',time='Actual elapsed intervals accumulated'),
        selection='Uncorrupted respective validation loss; fixed50/200 budgets',
        comparison='Clean-trained and augmented models on identical original inference masks; additional constant-time inference of augmented CfC',
        limitations='One target, one seed, already inspected test, original domain normalization before split. No90percent training loss;90percent test is extrapolation.'))
    started=time.monotonic()
    for stage,args in [('gru',['--model','gru']),('cfc',['--model','cfc']),('evaluation',['--evaluate'])]:
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_stage=stage);return
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free<3072:raise RuntimeError('Less than3GiB free GPU memory')
        with (OUT/(stage+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),*args],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',stage_name=stage,child_pid=child.pid,log=str(OUT/(stage+'.log')))
            code=child.wait()
        if code:raise RuntimeError(f'{stage} failed: exit{code}')
    status('completed',elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['gru','cfc']);parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    try:
        if args.model:train(args.model)
        elif args.evaluate:evaluate()
        else:queue()
    except Exception as error:
        import traceback
        if args.model:base.save(OUT/args.model/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
