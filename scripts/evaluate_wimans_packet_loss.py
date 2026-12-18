"""Paired inference-only WiMANS packet-loss experiment on native sequences."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/wimans/packet_loss'


def save(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def status(stage,**kwargs):
    save('status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def kept_indices(name,n,kind,rate,seed):
    if rate==0:return np.arange(n,dtype=np.int64)
    removed=int(np.floor(n*rate))
    assert 0<removed<=n-2
    entropy=int.from_bytes(hashlib.sha256(f'{name}/{kind}/{rate}/{seed}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(entropy)
    if kind=='iid':missing=rng.choice(np.arange(1,n-1),size=removed,replace=False)
    elif kind=='block':
        start=int(rng.integers(1,n-removed));missing=np.arange(start,start+removed)
    else:raise ValueError(kind)
    keep=np.ones(n,dtype=bool);keep[missing]=False
    indices=np.flatnonzero(keep)
    assert len(indices)==n-removed and indices[0]==0 and indices[-1]==n-1
    return indices


def download(names):
    import concurrent.futures
    sys.path.insert(0,str(ROOT/'scripts'))
    from download_wimans_reproduction import fetch
    expected={r['label']:r for r in json.loads((ROOT/'results/wimans/reproduction/dataset_manifest.json').read_text())['files']}
    native={r['label']:r for r in json.loads((ROOT/'results/wimans/native_lstm_pilot/raw_manifest.json').read_text())['files']}
    (ROOT/'data/raw/wimans/amp').mkdir(parents=True,exist_ok=True)
    status('downloading',completed=0,total=len(names))
    files=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,dict(label=name)) for name in names]
        for future in concurrent.futures.as_completed(futures):
            record=future.result();name=record['label']
            assert record['sha256']==expected[name]['sha256']==native[name]['amplitude_sha256']
            assert native[name]['raw_export_exact_match']
            files.append(record)
            status('downloading',completed=len(files),total=len(names))
            if len(files)%25==0:print('INPUTS',len(files),'/',len(names),flush=True)
    save('input_manifest.json',dict(files=sorted(files,key=lambda r:r['label']),
        note='Only previous 377 test inputs, checked against original export and raw-packet audit.'))
    status('inputs_ready',completed=len(files),total=len(names))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    names=json.loads((ROOT/'results/wimans/reproduction/split.json').read_text())['test']
    assert len(names)==377
    if args.download_only:
        download(names);return
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from sklearn.metrics import f1_score
    from src.analysis.wimans_confusion_metrics import confusion_metrics
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('GPU unavailable')
    sys.path.insert(0,str(ROOT/'data/raw/wimans/upstream/benchmark/wifi_csi'))
    from load_data import load_data_y,encode_data_y
    annotations=load_data_y(str(ROOT/'data/raw/wimans/upstream/dataset/annotation.csv'),['classroom'],['5'],['0','1','2','3','4','5'])
    mapping=dict(zip(annotations['label'].tolist(),encode_data_y(annotations,'activity')))
    y=np.stack([mapping[n] for n in names]).reshape(len(names),6,9).astype(bool)
    inputs=[];timestamps=[]
    expected={r['label']:r for r in json.loads((OUT/'input_manifest.json').read_text())['files']}
    time_hashes={}
    for name in names:
        path=ROOT/f'data/raw/wimans/amp/{name}.npy'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[name]['sha256']
        x=np.load(path,allow_pickle=False).reshape(-1,270)
        time_path=ROOT/f'data/processed/wimans/native_times/{name}.npz'
        time_hashes[name]=hashlib.sha256(time_path.read_bytes()).hexdigest()
        with np.load(time_path) as f:t=f['time_seconds']
        assert len(x)==len(t) and np.isfinite(t).all() and np.all(np.diff(t)>=0)
        inputs.append(x);timestamps.append(t)
    conditions=[('clean',0.,0)]+[(kind,rate,seed) for kind in ['iid','block'] for rate in [.1,.3,.5] for seed in [101,102,103]]
    protocol=dict(training_seed=39,mask_seeds=[101,102,103],conditions=conditions,
        test_recordings=names,time_file_sha256=time_hashes,
        packet_loss='Additional removal, exact floor(rate*N); first and last packet preserved, no interpolation or zero filling',
        models=['native_lstm','native_cfc_partial'],checkpoint_selection='Existing checkpoints selected on original test; exploratory inference only',
        limitation='One paired training seed. CfC training incomplete. SD over masks is not training uncertainty. Weak activity baseline and many absent positions.',
        cfc_time='Original model converts native seconds to milliseconds; retained intervals recomputed from original timestamps')
    save('protocol.json',protocol)
    (OUT/'masks').mkdir(exist_ok=True)
    for kind,rate,seed in conditions:
        key=f'{kind}_{int(rate*100)}_mask{seed}'
        masks={n:kept_indices(n,len(x),kind,rate,seed) for n,x in zip(names,inputs)}
        path=OUT/'masks'/f'{key}.npz'
        if path.exists():
            with np.load(path) as saved:
                for n in names:np.testing.assert_array_equal(saved[n],masks[n])
        else:np.savez_compressed(path,**masks)
    records=[];started=time.monotonic()
    for kind in ['native_lstm','native_cfc_partial']:
        stem='native_lstm' if kind=='native_lstm' else 'native_cfc'
        checkpoint=ROOT/f'results/wimans/{stem}/seed_39/best_model.pt'
        spec=importlib.util.spec_from_file_location(stem,ROOT/f'src/models/wimans_{stem}.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        model=module.WiMANSNativeLSTM() if stem=='native_lstm' else module.WiMANSNativeCfC()
        weights=torch.load(checkpoint,map_location='cpu')
        model.load_state_dict({k.replace('_orig_mod.',''):v for k,v in weights.items()})
        model=model.cuda().eval()
        if stem=='native_cfc':model.layer_cfc=torch.compile(model.layer_cfc)
        checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        for mask_kind,rate,seed in conditions:
            key=f'{mask_kind}_{int(rate*100)}_mask{seed}'
            pred_path=OUT/kind/f'{key}.npz';pred_path.parent.mkdir(exist_ok=True)
            status('evaluating',model=kind,condition=key,completed_cases=len(records),total_cases=38)
            begin=time.monotonic()
            if pred_path.exists():
                with np.load(pred_path) as f:
                    np.testing.assert_array_equal(f['targets'],y)
                    np.testing.assert_array_equal(f['names'],names)
                    assert str(f['checkpoint_sha256'])==checkpoint_hash
                    predicted=f['predicted']
            else:
                chunks=[]
                # PyTorch2.0 torch.compile needs version counters on its inputs;
                # inference_mode tensors lack them. no_grad matches our earlier
                # compiled WiMANS evaluation without enabling gradient recording.
                with np.load(OUT/'masks'/f'{key}.npz') as masks,torch.no_grad():
                    for offset in range(0,len(names),16):
                        batch=[];delta=[]
                        for j in range(offset,min(offset+16,len(names))):
                            keep=masks[names[j]];t=timestamps[j][keep]
                            batch.append(torch.from_numpy(inputs[j][keep]))
                            dt=np.diff(t,prepend=t[0]).astype(np.float32)
                            assert dt[0]==0 and np.all(dt>=0)
                            np.testing.assert_allclose(dt.sum(),timestamps[j][-1]-timestamps[j][0],rtol=1e-6)
                            delta.append(torch.from_numpy(dt))
                        lengths=torch.tensor([len(x) for x in batch])
                        x=pad_sequence(batch,batch_first=True).cuda()
                        logits=model(x,lengths) if stem=='native_lstm' else model(x,lengths,pad_sequence(delta,batch_first=True).cuda())
                        assert torch.isfinite(logits).all()
                        chunks.append((logits.sigmoid()>.5).cpu().numpy().reshape(-1,6,9))
                predicted=np.concatenate(chunks)
                np.savez_compressed(pred_path,targets=y,predicted=predicted,names=np.array(names),checkpoint_sha256=checkpoint_hash)
            if rate==0:
                previous=ROOT/f'results/wimans/confusion_matrices/{kind}/predictions.npz'
                with np.load(previous) as old:
                    at=list(old['seeds']).index(39)
                    np.testing.assert_array_equal(y,old['targets'])
                    np.testing.assert_array_equal(predicted,old['predicted'][at])
            counts,presence,metrics=confusion_metrics(y,predicted)
            active=y.any(axis=2)
            metrics['present_macro_f1']=float(f1_score(y[active],predicted[active],average='macro',zero_division=0))
            row=dict(model=kind,training_seed=39,loss_model=mask_kind,loss_rate=rate,mask_seed=seed,
                actual_removed_fraction=float(np.mean([int(np.floor(len(x)*rate))/len(x) for x in inputs])),
                checkpoint_sha256=checkpoint_hash,seconds=time.monotonic()-begin,**metrics)
            save(f'{kind}/{key}_metrics.json',row)
            records.append(row);save('partial_results.json',records)
            print(json.dumps(row),flush=True)
        del model,weights;torch.cuda.empty_cache()
    summary=[]
    for model in ['native_lstm','native_cfc_partial']:
        baseline=next(r for r in records if r['model']==model and r['loss_rate']==0)
        for loss in ['iid','block']:
            for rate in [0.,.1,.3,.5]:
                selected=[baseline] if rate==0 else [r for r in records if r['model']==model and r['loss_model']==loss and r['loss_rate']==rate]
                row=dict(model=model,loss_model=loss,loss_rate=rate,mask_repeats=len(selected))
                for metric in ['overall_accuracy','present_activity_accuracy','present_macro_f1','absent_accuracy','presence_recall']:
                    values=[r[metric] for r in selected]
                    row[metric+'_mean']=float(np.mean(values));row[metric+'_std_over_masks']=float(np.std(values,ddof=1)) if len(values)>1 else 0.
                    row[metric+'_change_from_clean']=float(np.mean(values)-baseline[metric])
                summary.append(row)
    save('summary.json',dict(rows=summary,limitations=protocol['limitation']))
    with (OUT/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    status('completed',cases=38,seconds=time.monotonic()-started)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
