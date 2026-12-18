"""Transfer the actual NFS-Fi MLP/GRU/CfC/mean/projection to WISDOM differences.

Architecture only: retain WISDOM seed1, split, Adam3e-4, batch8, and early stopping.
No cross-dataset weights, source/target fine-tuning, test predictions, or LR search.
"""
import argparse
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from prepare_wisdom_standardized import ROOT,digest,save
import run_nfsfi_validation_comparison as nfs

DATA=ROOT/'data/processed/wisdom/amplitude_difference_50x50'
OUT=ROOT/'results/wisdom/nfsfi_architecture_difference_seed1'
CASES=[('gru64','gru',64,'none'),('gru98','gru',98,'none'),
       ('cfc_real','cfc',64,'measured'),('cfc_constant','cfc',64,'constant')]
SEED=1
CLI_SCRIPT=Path(__file__).resolve()
CLI_ARGS=[]
FEATURE_MODE='amplitude_difference'
REPRESENTATION='Original WISDOM amplitude differences; first vector0; no extra z-score or time division'
REPORT_TITLE='WISDOM: NFS-Fi-Modellaufbau auf Amplitudendifferenzen'
REFERENCE_TITLE='Referenz, bisheriger zweischichtiger Aufbau auf denselben Differenzen'
REPORT_CAVEAT='Andere Architektur/Framework/Initialisierung; GRU ersetzt die frühere LSTM. Ein Seed, bekannter Fenstersplit. Kein isolierter Nachweis eines MLP- oder Zeitnutzens.'
REFERENCE_PATHS={name:ROOT/'results/wisdom/amplitude_difference_seed1'/name/'metrics.json'
                 for name in ['lstm','cfc_real','cfc_constant']}


def state(stage,**extra):
    save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra))


def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)


def model_for(case):
    _,kind,hidden,_=next(c for c in CASES if c[0]==case)
    seed_all()
    model=nfs.Model(kind,input_size=50,readout='mean',gru_hidden_size=hidden if kind=='gru' else 64,
                    cfc_hidden_size=64,cfc_backbone_units=128)
    # The source classifier has ten outputs. Give all variants the same new
    # six-class head regardless of recurrent initialization RNG consumption.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261110+SEED)
        model.model.classifier=nn.Linear(32,6)
    return model


def weight_hash(model,common=False):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if common and name.startswith(('model.gru.','model.fc.0.')):continue
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_split(split,mode,mean):
    assert split in ['train','validation'],'Test data are excluded from this pilot'
    x=np.load(DATA/f'{split}_x.npy')
    y=np.load(DATA/f'{split}_y.npy').argmax(1).astype(np.int64)
    with np.load(DATA/f'{split}_provenance.npz') as p:
        ts=p['local_timestamp_us'].copy();ids=p['window_id'].copy()
    dt=np.zeros(ts.shape,dtype=np.float32);dt[:,1:]=np.diff(ts,axis=1)/1e6
    assert x.shape[1:]==(50,50) and np.isfinite(x).all() and np.all(dt[:,1:]>0)
    if FEATURE_MODE=='amplitude_difference':assert np.all(x[:,0]==0)
    if FEATURE_MODE=='amplitude_sequence_zscore':
        assert np.max(np.abs(x.mean(1)))<1e-5
        sd=x.std(1);assert np.all((abs(sd-1)<1e-5)|(sd==0))
    if mode=='constant':dt[:,1:]=mean
    lengths=np.full(len(x),50,dtype=np.int64)
    return TensorDataset(torch.from_numpy(x),torch.from_numpy(dt),torch.from_numpy(lengths),torch.from_numpy(y)),ids


def train_mean():
    with np.load(DATA/'train_provenance.npz') as p:
        return float((np.diff(p['local_timestamp_us'],axis=1)/1e6).mean())


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    manifest=json.loads((DATA/'manifest.json').read_text())
    feature_info=manifest.get('feature_control',manifest.get('normalization',{'mode':'amplitude'}))
    assert feature_info['mode']==FEATURE_MODE
    checks={};models={case:model_for(case) for case,_,_,_ in CASES}
    for case,model in models.items():
        checks[case]=dict(parameters=sum(p.numel() for p in model.parameters()),
                          initial_sha256=weight_hash(model),common_initial_sha256=weight_hash(model,True))
    assert len({v['common_initial_sha256'] for v in checks.values()})==1
    assert checks['cfc_real']['initial_sha256']==checks['cfc_constant']['initial_sha256']
    small=models['gru64'];fixed=sum(p.numel() for n,p in small.named_parameters() if not n.startswith(('model.gru.','model.fc.0.')))
    counts={h:fixed+3*h*(64+h+2)+32*h+32 for h in range(1,513)}
    closest=min(counts,key=lambda h:(abs(counts[h]-checks['cfc_real']['parameters']),h))
    assert closest==98 and counts[98]==checks['gru98']['parameters']
    mean=train_mean();dataset,_=load_split('train','measured',mean)
    x,dt,lengths,y=next(iter(DataLoader(dataset,batch_size=4)))
    criterion=nn.CrossEntropyLoss()
    for case,model in models.items():
        model.eval();current=dt.clone()
        if case=='cfc_constant':current[:,1:]=mean
        logits=model(x,current,lengths);loss=criterion(logits,y);loss.backward()
        assert logits.shape==(4,6) and torch.isfinite(logits).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        checks[case]['finite_forward_and_gradients']=True
        # All samples are length50. Verify that masked mean pooling ignores
        # appended packets, which also tests the original InstanceNorm call layout.
        with torch.no_grad():
            extended=torch.cat([x,torch.full_like(x[:,:3],7)],1)
            extended_dt=torch.cat([current,torch.zeros_like(current[:,:3])],1)
            padded=model(extended,extended_dt,lengths)
        np.testing.assert_allclose(logits.detach().numpy(),padded.numpy(),atol=2e-6,rtol=1e-5)
        checks[case]['padding_invariance_max_abs_error']=float((padded-logits.detach()).abs().max())
    # Isolate the effect of the real vs constant time input with the same weights.
    with torch.no_grad():
        reference=models['cfc_real'];reference.eval()
        a=reference(x,dt,lengths);b=models['cfc_constant'](x,dt,lengths)
        np.testing.assert_array_equal(a.numpy(),b.numpy())
    files=[Path(__file__),ROOT/'scripts/run_nfsfi_validation_comparison.py',
           ROOT/'results/nfs_fi/official_demo/source/GRU_model.py']
    if CLI_SCRIPT!=Path(__file__).resolve():files.append(CLI_SCRIPT)
    protocol=dict(seed=SEED,cases=CASES,representation=REPRESENTATION,feature_mode=FEATURE_MODE,
        input_features=50,classes=6,packets=50,split=dict(train=12285,validation=1365,test_evaluation=False),
        architecture='Exact NFS-Fi Model: packet MLP50->128->64 with ReLU/InstanceNorm/dropout.1; one GRU/CfC; mean pooling; projection hidden->32->32 and linear32->6',
        cfc=dict(hidden=64,backbone=128,backbone_layers=1,activation='lecun_tanh',mode='default',mixed_memory=False),
        instance_norm='Exact source calls retained; affine=False, track_running_stats=False. On B,T,F input the last feature axis is normalized per packet; on B,F projection it normalizes each feature row.',
        training=dict(optimizer='Adam',learning_rate=.0003,weight_decay=0,epsilon=1e-7,batch_size=8,
            max_epochs=100,early_stopping=dict(monitor='validation_loss',start_epoch=6,patience=10,min_delta=.0001,restore_best=True)),
        scope='Transfer architecture only. No NFS-Fi weights or source/target pretraining. WISDOM optimizer/batch/selection retained; framework changes TF to PyTorch.',
        parameter_control=dict(chosen_gru_width=closest,method='Closest integer width1..512 by parameter count, without performance selection'),
        initialization=f'Fresh seed{SEED}, identical shared MLP/last projection/classifier; same complete state for real/constant CfC. New dimensions cannot use old70->35 initial weights.',
        time=dict(unit='seconds',training_mean=mean,constant='Training mean for all steps after first',first_delta=0),
        models=checks,data_manifest_sha256=digest(DATA/'manifest.json'),
        torch=torch.__version__,gpu_policy='At least2048MiB free, maximum25percent total GPU memory per worker; sequential cases',
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in files},
        limitations=f'Exploratory seed{SEED}, known validation, original recording-overlapping split/global clipping. GRU vs prior LSTM changes recurrent cell as well as whole architecture. Not architecture-only causal isolation, not the full NFS-Fi training protocol.')
    # Canonicalize tuple-valued case definitions before comparing saved JSON.
    protocol=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists():
        old=json.loads((OUT/'protocol.json').read_text())
        if old!=protocol:
            assert not any((OUT/case/'history.csv').exists() for case,_,_,_ in CASES),'Cannot revise protocol after training started'
            for key in ['cases','architecture','training','models','data_manifest_sha256']:
                assert old[key]==protocol[key],f'Unexpected pre-training protocol change: {key}'
            save(OUT/'protocol.json',protocol)
    else:save(OUT/'protocol.json',protocol)
    save(OUT/'preflight.json',dict(passed=True,models=checks,exact_shared_initialization=True,
        real_constant_same_weights_same_times_exact_output=True,training_windows_used=4,test_evaluated=False))
    snapshot=OUT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for path in files:shutil.copyfile(path,snapshot/path.name)
    return protocol


def evaluate(model,loader,device):
    model.eval();total=0.;truth=[];pred=[];probs=[]
    with torch.no_grad():
        for batch in loader:
            x,dt,lengths,y=[a.to(device) for a in batch]
            logits=model(x,dt,lengths);total+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
            truth.extend(y.cpu().tolist());pred.extend(logits.argmax(1).cpu().tolist());probs.append(logits.softmax(1).cpu().numpy())
    return total/len(truth),np.asarray(truth),np.asarray(pred),np.concatenate(probs)


def worker(case):
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.cuda.set_per_process_memory_fraction(.25,0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=OUT/case;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'history.csv').exists():raise RuntimeError(f'Refusing partial overwrite: {folder}')
    _,kind,hidden,mode=next(c for c in CASES if c[0]==case)
    protocol=json.loads((OUT/'protocol.json').read_text());assert protocol['data_manifest_sha256']==digest(DATA/'manifest.json')
    mean=protocol['time']['training_mean'];datasets={s:load_split(s,mode,mean) for s in ['train','validation']}
    loaders={s:DataLoader(datasets[s][0],batch_size=8 if s=='train' else 128,shuffle=s=='train',num_workers=0,
                          generator=torch.Generator().manual_seed(SEED)) for s in datasets}
    model=model_for(case)
    assert weight_hash(model)==protocol['models'][case]['initial_sha256']
    assert weight_hash(model,True)==protocol['models'][case]['common_initial_sha256']
    torch.save(model.state_dict(),folder/'initial_state.pt')
    (folder/'architecture.txt').write_text(str(model)+'\n')
    save(folder/'config.json',dict(case=case,model=kind,hidden=hidden,seed=SEED,parameters=sum(p.numel() for p in model.parameters()),
        training=protocol['training'],data_dir=str(DATA),data_manifest_sha256=protocol['data_manifest_sha256'],
        time_mode=mode,training_mean_seconds=mean,source_sha256=protocol['source_sha256'],
        feature_mode=FEATURE_MODE,representation=REPRESENTATION,
        initial_sha256=weight_hash(model),common_initial_sha256=weight_hash(model,True),evaluation_split='validation',
        gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    device=torch.device('cuda');model=model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003,eps=1e-7,weight_decay=0)
    best=float('inf');best_epoch=None;wait=0;start=time.monotonic()
    fields=['epoch','loss','accuracy','val_loss','val_accuracy','epoch_seconds']
    with (folder/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();f.flush()
        for epoch in range(1,101):
            before=time.monotonic();model.train();total=0.;correct=0;n=0
            for batch in loaders['train']:
                x,dt,lengths,y=[a.to(device) for a in batch]
                optimizer.zero_grad(set_to_none=True);logits=model(x,dt,lengths)
                loss=nn.functional.cross_entropy(logits,y)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();optimizer.step()
                total+=loss.item()*len(y);correct+=(logits.argmax(1)==y).sum().item();n+=len(y)
            val_loss,y,p,_=evaluate(model,loaders['validation'],device)
            row=dict(epoch=epoch,loss=total/n,accuracy=correct/n,val_loss=val_loss,
                     val_accuracy=float((y==p).mean()),epoch_seconds=time.monotonic()-before)
            writer.writerow(row);f.flush()
            if epoch>=6:
                if val_loss<best-.0001:
                    best=val_loss;best_epoch=epoch;wait=0
                    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'best_state.pt')
                else:wait+=1
            save(folder/'status.json',dict(stage='training',completed_epochs=epoch,max_epochs=100,
                best_epoch=best_epoch,patience_used=wait,metrics=row,pid=os.getpid()))
            print(json.dumps(row),flush=True)
            if wait>=10:break
    model.load_state_dict(torch.load(folder/'best_state.pt',map_location=device))
    val_loss,truth,pred,prob=evaluate(model,loaders['validation'],device)
    np.savez_compressed(folder/'validation_predictions.npz',truth=truth,predicted=pred,probabilities=prob,window_ids=datasets['validation'][1])
    result=dict(evaluation_split='validation',epochs=epoch,seconds=time.monotonic()-start,
        early_stopping_best_epoch=best_epoch,validation_loss=val_loss,
        validation_accuracy_sample_weighted=float(accuracy_score(truth,pred)),validation_macro_f1=float(f1_score(truth,pred,average='macro')),
        confusion_matrix=confusion_matrix(truth,pred,labels=range(6)).tolist(),parameters=sum(p.numel() for p in model.parameters()),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),test_evaluated=False)
    save(folder/'metrics.json',result);save(folder/'status.json',dict(stage='completed',epochs=epoch,best_epoch=best_epoch,pid=os.getpid()))


def verify(case):
    from sklearn.metrics import accuracy_score,f1_score
    p=OUT/case;m=json.loads((p/'metrics.json').read_text());cfg=json.loads((p/'config.json').read_text())
    assert m['evaluation_split']=='validation' and not (p/'test_predictions.npz').exists()
    y=np.load(DATA/'validation_y.npy').argmax(1)
    with np.load(DATA/'validation_provenance.npz') as source,np.load(p/'validation_predictions.npz') as result:
        np.testing.assert_array_equal(result['truth'],y);np.testing.assert_array_equal(result['window_ids'],source['window_id'])
        assert np.isfinite(result['probabilities']).all() and np.allclose(result['probabilities'].sum(1),1,atol=1e-5)
        assert np.array_equal(result['predicted'],result['probabilities'].argmax(1))
        assert np.isclose(m['validation_accuracy_sample_weighted'],accuracy_score(y,result['predicted']))
        assert np.isclose(m['validation_macro_f1'],f1_score(y,result['predicted'],average='macro'))
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert cfg['initial_sha256']==protocol['models'][case]['initial_sha256']
    assert cfg['feature_mode']==FEATURE_MODE
    if case=='cfc_constant':
        a=torch.load(OUT/'cfc_real/initial_state.pt',map_location='cpu');b=torch.load(p/'initial_state.pt',map_location='cpu')
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    save(p/'verification.json',dict(passed=True,validation_windows=len(y),test_evaluated=False))


def report():
    rows=[]
    for case,_,_,_ in CASES:
        if not (OUT/case/'verification.json').exists():continue
        m=json.loads((OUT/case/'metrics.json').read_text());rows.append(dict(case=case,**m))
    save(OUT/'comparison.json',dict(completed=len(rows),planned=4,seed=SEED,rows=rows,
        scope='Validation only; NFS-Fi architecture, unchanged WISDOM training budget',representation=REPRESENTATION))
    text='# '+REPORT_TITLE+'\n\n'
    text+=f'Abgeschlossen und geprüft: {len(rows)}/4. Seed{SEED}, ausschließlich Validierung.\n\n'
    text+='| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |\n|---|---:|---:|---:|---:|\n'
    for r in rows:text+=f"| {r['case']} | {r['parameters']} | {r['validation_accuracy_sample_weighted']*100:.2f} % | {r['validation_macro_f1']*100:.2f} % | {r['early_stopping_best_epoch']} |\n"
    text+='\n'+REFERENCE_TITLE+':\n\n'
    text+='| Modell | Accuracy | Macro-F1 |\n|---|---:|---:|\n'
    for name,path in REFERENCE_PATHS.items():
        m=json.loads(path.read_text())
        text+=f"| {name} | {m['validation_accuracy_sample_weighted']*100:.2f} % | {m['validation_macro_f1']*100:.2f} % |\n"
    text+='\n'+REPORT_CAVEAT+'\n'
    (OUT/'RESULTS.md').write_text(text)


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();report()
    for case,_,_,_ in CASES:
        if (OUT/case/'verification.json').exists():continue
        if (OUT/case/'metrics.json').exists():verify(case);report();continue
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():state('stopped_between_runs',next_case=case);return
            try:
                proc=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                if proc.returncode==0 and int(proc.stdout.splitlines()[0])>=2048:break
                reason=(proc.stderr or proc.stdout).strip()
            except Exception as e:reason=repr(e)
            state('waiting_for_gpu',next_case=case,reason=reason);time.sleep(30)
        with (OUT/f'{case}.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(CLI_SCRIPT),*CLI_ARGS,'--case',case],cwd=ROOT,
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state('training',case=case,child_pid=child.pid,log=str(OUT/f'{case}.log'))
            code=child.wait()
        if code:raise RuntimeError(f'{case} failed with exit{code}; see log')
        verify(case);report()
    state('completed',completed_cases=4)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--case',choices=[c[0] for c in CASES]);args=parser.parse_args()
    try:
        # Expected source warnings: affine=False InstanceNorm call dimensions
        # and ignored GRU inter-layer dropout with a single recurrent layer.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='dropout option adds dropout after all but last recurrent layer.*')
            warnings.filterwarnings('ignore',message="input's size at dim=.*does not match num_features.*")
            if args.prepare_only:prepare();report()
            elif args.case:worker(args.case)
            else:queue()
    except Exception:
        state('failed',case=args.case,error=traceback.format_exc());raise
