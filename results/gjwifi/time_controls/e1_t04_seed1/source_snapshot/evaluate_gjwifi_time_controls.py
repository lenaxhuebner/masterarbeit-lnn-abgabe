"""Frozen GJWiFi CfC: native, train-mean constant and shuffled packet intervals."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from src.training.metrics import macro_f1_score
import evaluate_gjwifi_packet_loss as old

OUT=ROOT/'results/gjwifi/time_controls/e1_t04_seed1'
RATES=[0.,.1,.2,.3,.4,.5]
MASK_SEEDS=[1,2,3,4,5]
MODES=['native','constant','shuffled']

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
def status(stage,**kw):save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),**kw))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def transform(dt,lengths,ids,mode,constant,condition):
    result=dt.clone()
    for i,n in enumerate(lengths.tolist()):
        if mode=='constant':result[i,1:n]=constant
        elif mode=='shuffled':
            seed=int.from_bytes(hashlib.sha256(f'{condition}:{ids[i]}:time_shuffle'.encode()).digest()[:8],'little')
            order=np.random.default_rng(seed).permutation(n-1)
            result[i,1:n]=dt[i,1:n][torch.as_tensor(order,device=dt.device)]
        result[i,0]=0.;result[i,n:]=0.
    return result

def train_mean(dataset):
    bounds={}
    for r in dataset.rows:
        if r['split']!='train':continue
        key=(r['times_relative_path'],r['recording_id'])
        start,stop=int(r['frame_start']),int(r['frame_stop'])
        a,b=bounds.get(key,(start,stop));bounds[key]=(min(a,start),max(b,stop))
    total=0.;count=0
    for (name,recording),(a,b) in bounds.items():
        times=np.asarray(dataset._shard(name,times=True)[a:b],dtype=np.float64)
        delta=np.diff(times);assert np.all(delta>0)
        total+=float(delta.sum());count+=len(delta)
    return total/count,count

def aggregate(rows):
    per_subject=[];summary=[]
    for mode in MODES:
        for loss in ['iid','burst']:
            for rate in RATES:
                persons=[]
                for subject in range(1,11):
                    a=[r for r in rows if (r['mode'],r['loss_model'],r['rate'],r['subject'])==(mode,loss,rate,subject)]
                    if len(a)!=(1 if rate==0 else 5):continue
                    r=dict(mode=mode,loss_model=loss,rate=rate,subject=subject,mask_count=len(a))
                    for metric in ['accuracy','f1_macro','changed_prediction_fraction','mean_abs_probability_change']:
                        r[metric]=float(np.mean([x[metric] for x in a]))
                    per_subject.append(r);persons.append(r)
                if persons:
                    r=dict(mode=mode,loss_model=loss,rate=rate,subjects=len(persons))
                    for metric in ['accuracy','f1_macro','changed_prediction_fraction','mean_abs_probability_change']:
                        r[metric]=float(np.mean([x[metric] for x in persons]))
                        r[metric+'_std_over_subjects']=float(np.std([x[metric] for x in persons],ddof=1)) if len(persons)>1 else None
                    summary.append(r)
    save(OUT/'summary.json',dict(completed_rows=len(rows),planned_rows=1560,rows=rows,per_subject=per_subject,summary=summary,
        note='Mask means within person, then equal mean across10 persons. One training seed, no retraining; shuffled preserves elapsed duration, constant does not.'))
    old._write_csv(OUT/'summary.csv',summary)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (OUT/'protocol.json').exists(),'Refusing overwrite'
    sources=[]
    for subject in range(1,11):
        path,s=old._single_summary(ROOT/old.DEFAULT_RUN_ROOT/old.MODEL_DIRS['cfc'],'cfc',subject)
        assert Path(s['checkpoint_path']).exists()
        sources.append(dict(subject=subject,summary=str(path),summary_sha256=sha(path),checkpoint=s['checkpoint_path'],checkpoint_sha256=sha(s['checkpoint_path'])))
    baseline={}
    with (ROOT/'results/gjwifi/packet_loss/e1_t04_seed1/packet_loss_raw.csv').open() as f:
        for r in csv.DictReader(f):
            if r['model']=='cfc':baseline[(int(r['subject']),r['loss_model'],float(r['loss_rate']),int(r['loss_seed']))]=r
    save(OUT/'protocol.json',dict(subjects=list(range(1,11)),training_seed=1,modes=MODES,rates=RATES,mask_seeds=MASK_SEEDS,
        checkpoint_selection='Existing validation-loss checkpoints; no new training or selection',
        constant='Mean positive train intervals per LOSO fold; training recording window-covered ranges, no test statistics; same constant under all loss rates. First delta0.',
        shuffled='Positive retained intervals deterministically permuted per test sample and loss condition; first/padding0; same duration, interval multiset, amplitudes and order',
        pairing='Same original GJWiFiDataset loss masks for every mode; transform only delta_times after collation. Rate0 evaluated once and copied to both loss-type summaries.',
        loss='iid and burst8, five masks per positive rate as in prior packet-loss experiment',
        native_check='Native accuracy and Macro-F1 must reproduce earlier evaluation for every condition',
        metrics='Accuracy, macroF1, changed labels and probability differences against native on same examples',
        limitations='Test-time intervention on frozen native-trained CfC only; no retraining under modified clocks. Shuffle is one deterministic permutation per sample/condition. One training seed. Known exploratory test.',
        sources=sources,script_sha256=sha(__file__)))
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'scripts/evaluate_gjwifi_packet_loss.py',ROOT/'src/data/gjwifi/dataset.py',ROOT/'src/models/cfc.py']:
        shutil.copy2(p,snap/p.name)
    # Check clock controls independently before touching checkpoints.
    d=torch.tensor([[0.,.01,.03,.02,0.]])
    lengths=torch.tensor([4]);ids=['preflight']
    fixed=transform(d,lengths,ids,'constant',.005,'probe')
    torch.testing.assert_close(fixed,torch.tensor([[0.,.005,.005,.005,0.]]))
    shuffled=transform(d,lengths,ids,'shuffled',.005,'probe')
    torch.testing.assert_close(shuffled[0,1:4].sort().values,d[0,1:4].sort().values)
    from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib
    while free_gpu_mib()<2048:
        status('waiting_for_gpu_memory');time.sleep(15)
    assert torch.cuda.is_available(),'CUDA unavailable'
    torch.cuda.set_per_process_memory_fraction(.28);torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda');rows=[];started=time.monotonic()
    for source in sources:
        subject=source['subject'];s=json.loads(Path(source['summary']).read_text());model=old._build_model(s,device)
        fold_constant=None
        conditions=[('iid',0.,0)]+[(loss,rate,seed) for loss in ['iid','burst'] for rate in RATES[1:] for seed in MASK_SEEDS]
        for loss,rate,seed in conditions:
            if (OUT/'STOP_AFTER_CURRENT').exists():aggregate(rows);status('stopped_between_conditions',completed_rows=len(rows));return
            if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB disk reserve')
            status('evaluating',subject=subject,loss_model=loss,rate=rate,mask_seed=seed,completed_rows=len(rows),planned_rows=1560)
            loader,n,remaining=old._test_loader(s,rate=rate,loss_seed=seed,loss_model=loss,time_mode='preserve')
            if fold_constant is None:
                fold_constant,count=train_mean(loader.dataset.dataset)
                save(OUT/f'subject_{subject:02d}_clock.json',dict(constant_seconds=fold_constant,training_intervals=count))
            labels=[];sample_ids=[];prob={m:[] for m in MODES}
            condition=f'{subject}:{loss}:{rate}:{seed}'
            with torch.no_grad():
                for batch in loader:
                    x=batch['signals'].to(device);dt=batch['delta_times'].to(device);lengths=batch['length'].to(device)
                    labels.append(batch['label'].numpy());sample_ids.extend(batch['sample_id'])
                    for mode in MODES:
                        controlled=transform(dt,lengths,batch['sample_id'],mode,fold_constant,condition)
                        logits=model(x,controlled,lengths);assert torch.isfinite(logits).all()
                        prob[mode].append(logits.softmax(1).cpu().numpy())
            truth=np.concatenate(labels);prob={m:np.concatenate(a) for m,a in prob.items()};native=prob['native'].argmax(1)
            for mode in MODES:
                pred=prob[mode].argmax(1)
                row=dict(subject=subject,model='cfc',mode=mode,loss_model=loss,rate=rate,mask_seed=seed,
                    accuracy=float(np.mean(pred==truth)),f1_macro=macro_f1_score(torch.from_numpy(truth),torch.from_numpy(pred),num_classes=6),
                    changed_prediction_fraction=float(np.mean(pred!=native)),mean_abs_probability_change=float(np.abs(prob[mode]-prob['native']).mean()),remaining_fraction=remaining)
                if mode=='native':
                    expected=baseline[(subject,loss,rate,seed)]
                    assert np.isclose(row['f1_macro'],float(expected['f1_macro']),atol=1e-8,rtol=0),'Native F1 differs from previous evaluation'
                    assert np.isclose(row['accuracy'],float(expected['accuracy']),atol=1e-8,rtol=0),'Native accuracy differs from previous evaluation'
                rows.append(row)
                if rate==0:rows.append(dict(row,loss_model='burst'))
                np.savez_compressed(OUT/f's{subject:02d}_{loss}_r{int(rate*100):02d}_m{seed}_{mode}.npz',
                    sample_ids=np.array(sample_ids),y_true=truth,y_pred=pred,probabilities=prob[mode])
            old._write_csv(OUT/'metrics.csv',rows)
            print(json.dumps(dict(subject=subject,loss_model=loss,rate=rate,mask_seed=seed,completed_rows=len(rows))),flush=True)
        aggregate(rows);del model;torch.cuda.empty_cache()
    assert len(rows)==1560
    aggregate(rows);status('completed',completed_rows=len(rows),elapsed_seconds=time.monotonic()-started)

if __name__=='__main__':
    try:main()
    except Exception as e:status('failed',error=repr(e));raise
