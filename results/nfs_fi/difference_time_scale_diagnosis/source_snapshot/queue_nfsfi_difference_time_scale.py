"""Amplitude differences: validation-selected learning-rate search for scaled time versus constant one."""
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
import torch

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/difference_time_scale_diagnosis'
SPLIT=ROOT/'results/nfs_fi/overnight_mean_time/target_01/splits.json'
MODES=['real_scaled','constant_one']
TIMES=dict(real_scaled='no_embedding_train_mean',constant_one='no_embedding_constant_one')
FACTORS=[.3,1.,3.]
SEARCH=[dict(mode=mode,factor=factor) for mode in MODES for factor in FACTORS]
REPEAT=[dict(mode=mode,seed=seed) for seed in [11,12] for mode in MODES]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def search_name(job):
    return job['mode']+'_lr'+str(job['factor']).replace('.','p')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__).resolve(),ROOT/'scripts/run_nfsfi_validation_comparison.py',SPLIT]
    protocol=dict(target=1,seeds=[10,11,12],training_runs=10,search_runs=6,repeat_runs=4,
        features='117 adjacent amplitude differences plus zero channel; first vector zero, no zscore, no division by time; no RSSI/phase/time embedding',
        timing=TIMES,scale_source='Mean positive native interval in source_train only; first/padding zero',
        search_seed=10,factors=FACTORS,search=SEARCH,
        learning_rates='Multiply PT .0001, FT MLP .003 and FT recurrent .0009 by the same factor; same three factors for both time modes',
        fixed=dict(pt_epochs=50,ft_epochs=200,pt_weight_decay=.001,ft_weight_decay=.001,
                   readout='mean',hidden=64,backbone=128),
        selection='Per mode: minimum target-validation loss after best source-validation PT; exact ties choose lower learning-rate factor. No test loader during search.',
        final='Lock both choices before any new test evaluation. Evaluate chosen seed10 checkpoints, then train chosen settings on seeds11/12. No seed-specific retuning.',
        baseline='Existing amplitude-difference GRU and unscaled CfC real/constant results are references, not part of LR selection. GRU is not retuned in this CfC-specific diagnosis.',
        limitations='Known exploratory target1 split, target_val only60, selecting seed10 and reporting it with repeats is not independent confirmation. Other seeds receive fixed choices.',
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        base.save(path,protocol)
        snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
        for p in files[:2]:shutil.copy2(p,snap/p.name)


def selection():
    rows=[]
    for job in SEARCH:
        folder=OUT/'search/seed_10'/search_name(job)
        result=json.loads((folder/'validation_results.json').read_text())
        assert result['test_evaluated'] is False
        assert not (folder/'results.json').exists() and not (folder/'test_predictions.npz').exists()
        cfg=json.loads((folder/'config.json').read_text())
        rows.append(dict(**job,folder=str(folder),validation=result,config=cfg))
    for row in rows[1:]:
        for key in ['full_initial_sha256','common_initial_sha256','splits_sha256','feature_control','parameter_count']:
            assert row['config'][key]==rows[0]['config'][key],key
    selected={mode:min((r for r in rows if r['mode']==mode),
        key=lambda r:(r['validation']['best_finetuning']['val_loss'],r['factor'])) for mode in MODES}
    base.save(OUT/'selection.json',dict(locked_before_test=True,criterion='Minimum target-validation loss, lower factor tie-break',
                                      candidates=rows,selected=selected))
    return selected


def baseline(seed):
    return ((ROOT/'results/nfs_fi/amplitude_differences_target1_seed10') if seed==10 else
            ROOT/'results/nfs_fi/amplitude_difference_confirmation_target1'/f'seed_{seed}')/'gru_no_time/config.json'


def train(mode,factor,seed,search=False):
    base.OUT=OUT/('search/seed_10' if search else f'final/seed_{seed}')
    name=search_name(dict(mode=mode,factor=factor)) if search else mode
    base.run('cfc',readout='mean',pt_lr=.0001*factor,pt_weight_decay=.001,
        ft_mlp_lr=.003*factor,ft_temporal_lr=.0009*factor,
        run_name=name,baseline_config=baseline(seed),seed=seed,splits_override=SPLIT,
        time_mode=TIMES[mode],feature_mode='amplitude_difference',evaluate_test=not search)


def evaluate_selected(mode):
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    selected=json.loads((OUT/'selection.json').read_text())
    assert selected['locked_before_test']
    chosen=selected['selected'][mode]
    folder=Path(chosen['folder'])
    if (folder/'results.json').exists():raise RuntimeError('Refusing duplicate test evaluation')
    cfg=chosen['config'];torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.4,device=0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    base.OUT=OUT/'selected_test_verification'/mode
    bundle=base.load_bundle();splits=json.loads(SPLIT.read_text())
    timing=base.time_control(bundle,splits,TIMES[mode])
    bundle,features=base.feature_control(bundle,'amplitude_difference')
    assert timing==cfg['timing_control'] and features==cfg['feature_control']
    loader=base.DataLoader(base.Samples(splits['target_test'],bundle),batch_size=64,shuffle=False,num_workers=0)
    model=base.Model('cfc',readout='mean',input_size=118).cuda()
    checkpoint=torch.load(folder/'best_finetuning.pt',map_location='cuda')
    model.load_state_dict(checkpoint['state']);model.eval()
    truth=[];pred=[];prob=[];loss_sum=0
    with torch.no_grad():
        for batch in loader:
            x,dt,lengths,y=[v.cuda() for v in batch]
            logits=model(x,dt,lengths)
            assert torch.isfinite(logits).all()
            loss=torch.nn.functional.cross_entropy(logits,torch.nn.functional.one_hot(y,10).float())
            loss_sum+=float(loss)*len(y)
            truth.append(y.cpu().numpy());pred.append(logits.argmax(1).cpu().numpy())
            prob.append(logits.softmax(1).cpu().numpy())
    truth=np.concatenate(truth);pred=np.concatenate(pred);prob=np.concatenate(prob)
    np.testing.assert_array_equal(truth,[r['label'] for r in splits['target_test']])
    np.savez_compressed(folder/'test_predictions.npz',y_true=truth,y_pred=pred,probabilities=prob,
                        sample_ids=np.array([r['id'] for r in splits['target_test']]))
    result=dict(test_accuracy=float(accuracy_score(truth,pred)),test_macro_f1=float(f1_score(truth,pred,average='macro')),
        test_loss=loss_sum/len(truth),test_samples=len(truth),completed_pt_epochs=50,completed_ft_epochs=200,
        best_pt_epoch=chosen['validation']['best_pretraining']['epoch'],best_ft_epoch=checkpoint['epoch'],
        confusion_counts=confusion_matrix(truth,pred,labels=np.arange(10)).tolist(),
        selection_file=str(OUT/'selection.json'),test_after_selection=True)
    base.save(folder/'results.json',result)


def aggregate():
    if not (OUT/'selection.json').exists():return 0
    selected=json.loads((OUT/'selection.json').read_text())['selected'];rows=[]
    for seed in [10,11,12]:
        for mode in MODES:
            path=Path(selected[mode]['folder']) if seed==10 else OUT/f'final/seed_{seed}'/mode
            if not (path/'results.json').exists():continue
            rows.append(dict(seed=seed,mode=mode,factor=selected[mode]['factor'],
                result=json.loads((path/'results.json').read_text()),folder=str(path)))
    groups={}
    for mode in MODES:
        values=[r['result'] for r in rows if r['mode']==mode]
        if values:groups[mode]=dict(n=len(values),**{m:dict(mean=float(np.mean([v[m] for v in values])),
            sample_std=float(np.std([v[m] for v in values],ddof=1)) if len(values)>1 else None)
            for m in ['test_accuracy','test_macro_f1']})
    paired=[]
    for seed in [10,11,12]:
        pair={r['mode']:r['result'] for r in rows if r['seed']==seed}
        if len(pair)==2:paired.append(dict(seed=seed,**{m:pair['real_scaled'][m]-pair['constant_one'][m]
            for m in ['test_accuracy','test_macro_f1']}))
    base.save(OUT/'summary.json',dict(completed=len(rows),planned=6,results=rows,per_condition=groups,
        paired_real_minus_constant=paired,selection=str(OUT/'selection.json'),
        note='Seed10 used for validation search; seeds11/12 fixed repeats. Three seeds, one target; exploratory known test.'))
    return len(rows)


def worker(task,index):
    if task=='search':
        job=SEARCH[index];train(job['mode'],job['factor'],10,search=True)
    elif task=='evaluate':evaluate_selected(MODES[index])
    elif task=='repeat':
        job=REPEAT[index]
        chosen=json.loads((OUT/'selection.json').read_text())['selected'][job['mode']]
        train(job['mode'],chosen['factor'],job['seed'])
    else:raise ValueError(task)


def launch(task,index):
    while True:
        if (OUT/'STOP_AFTER_CURRENT').exists():return False
        if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free>=3072:break
        status('waiting_for_gpu_memory',task=task,index=index,free_mib=free);time.sleep(15)
    log_path=OUT/f'{task}_{index:02d}.log'
    with log_path.open('a') as log:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--task',task,'--index',str(index)],
                               cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        status('running',task=task,index=index,child_pid=child.pid,log=str(log_path))
        print(json.dumps(dict(event='started',task=task,index=index,log=str(log_path))),flush=True)
        code=child.wait()
    if code:raise RuntimeError(f'{task}/{index} failed with exit{code}; see {log_path}')
    print(json.dumps(dict(event='completed',task=task,index=index)),flush=True)
    return True


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:return
    if (OUT/'queue_status.json').exists():raise RuntimeError('Refusing an existing queue; inspect it before restarting')
    started=time.monotonic()
    for index in range(6):
        if not launch('search',index):status('stopped_between_runs');return
    selection()
    for index in range(2):
        if not launch('evaluate',index):status('stopped_between_runs');return
        aggregate()
    for index in range(4):
        if not launch('repeat',index):status('stopped_between_runs');return
        aggregate()
    status('completed',completed=aggregate(),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--task',choices=['search','evaluate','repeat'])
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    try:
        if args.task:worker(args.task,args.index)
        else:main(args.prepare_only)
    except Exception as error:
        import traceback
        if not args.task:status('failed',error=repr(error))
        traceback.print_exc();sys.exit(1)
