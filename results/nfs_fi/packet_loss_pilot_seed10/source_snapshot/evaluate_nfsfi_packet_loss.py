"""Short inference-only packet-loss pilot on frozen mean-readout checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/packet_loss_pilot_seed10'
MULTI=ROOT/'results/nfs_fi/time_controls_multi_target'
NIGHT=ROOT/'results/nfs_fi/overnight_mean_time'
MASK_SEEDS=[101,102,103]
VARIANTS=['gru','cfc_real','cfc_constant_input','cfc_constant_trained']


class BudgetReached(Exception):pass


def status(stage,**kwargs):
    base.save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def keep_indices(n,pattern,rate,seed,sample_id):
    if rate==0 or n<=2:return np.arange(n)
    digest=hashlib.sha256(f'{seed}:{pattern}:{sample_id}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
    count=min(n-2,int(np.floor(rate*n+.5)))
    if pattern=='iid':drop=rng.permutation(np.arange(1,n-1))[:count]
    elif pattern=='block':
        center=int(rng.integers(1,n-1))
        start=int(np.clip(center-count//2,1,n-1-count))
        drop=np.arange(start,start+count)
    else:raise ValueError(pattern)
    mask=np.ones(n,dtype=bool);mask[drop]=False
    return np.flatnonzero(mask)


def retained_deltas(dt,indices):
    times=np.cumsum(dt,dtype=np.float64)
    kept=times[indices]
    return np.diff(kept,prepend=kept[0]).astype(np.float32)


def preflight():
    dt=np.array([0,.01,.03,.02,.04,.01,.05],dtype=np.float32)
    hashes=[]
    for pattern in ['iid','block']:
        previous=set(range(len(dt)))
        for rate in [0,.2,.5,.7,.9]:
            ix=keep_indices(len(dt),pattern,rate,101,'example')
            assert ix[0]==0 and ix[-1]==len(dt)-1
            assert len(ix)>=2 and np.all(np.diff(ix)>0)
            assert set(ix)<=previous;previous=set(ix)
            np.testing.assert_array_equal(ix,keep_indices(len(dt),pattern,rate,101,'example'))
            delta=retained_deltas(dt,ix)
            assert delta[0]==0 and np.all(delta[1:]>0)
            np.testing.assert_allclose(delta.sum(),dt.sum(),atol=1e-7)
            if rate==0:np.testing.assert_array_equal(delta,dt)
            hashes.append(hashlib.sha256(ix.tobytes()).hexdigest())
    for n in [1,2]:assert len(keep_indices(n,'iid',.9,101,'short'))==n
    base.save(OUT/'preflight.json',dict(deterministic_shared_masks=True,nested_loss_masks=True,
        first_last_retained=True,elapsed_time_preserved=True,short_sequences=True,mask_hashes=hashes))


def references(target):
    folder=MULTI/f'target_{target:02d}'/'seed_10'
    if target==1:
        original=ROOT/'results/nfs_fi/overnight_no_embedding/seed_10'
        return {'gru':original/'gru','cfc':original/'cfc','constant':folder/'cfc_no_embedding_constant'}
    return {'gru':folder/'gru_no_embedding','cfc':folder/'cfc_no_embedding',
            'constant':folder/'cfc_no_embedding_constant'}


def summarize(results,complete=False):
    baseline={(r['target'],r['variant']):r for r in results if r['pattern']=='clean'}
    groups={}
    for variant in VARIANTS:
        for pattern in ['clean','iid','block']:
            for rate in ([0] if pattern=='clean' else [.2,.5,.7,.9]):
                target_means=[]
                for target in [1,2,3]:
                    rows=[r for r in results if r['target']==target and r['variant']==variant
                          and r['pattern']==pattern and r['requested_rate']==rate]
                    if len(rows)!=(1 if pattern=='clean' else 3):continue
                    target_means.append(dict(target=target,accuracy=float(np.mean([r['accuracy'] for r in rows])),
                        macro_f1=float(np.mean([r['macro_f1'] for r in rows])),
                        mask_accuracy_std=float(np.std([r['accuracy'] for r in rows],ddof=1)) if len(rows)>1 else None,
                        actual_loss=float(np.mean([r['actual_packet_loss'] for r in rows])),
                        accuracy_drop=baseline[(target,variant)]['accuracy']-float(np.mean([r['accuracy'] for r in rows]))))
                if target_means:groups[f'{variant}_{pattern}_{rate}']=dict(targets=target_means,
                    accuracy_equal_target_mean=float(np.mean([r['accuracy'] for r in target_means])),
                    macro_f1_equal_target_mean=float(np.mean([r['macro_f1'] for r in target_means])),
                    accuracy_drop_equal_target_mean=float(np.mean([r['accuracy_drop'] for r in target_means])))
    base.save(OUT/'summary.json',dict(completed_metrics=len(results),planned_metrics=300,
        complete=complete,results=results,groups=groups,
        note='Clean-trained frozen checkpoints, seed10; three loss masks are not training seeds. Equal target weighting; previously inspected tests.'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing experiment')
    started=time.monotonic();deadline=started+1740
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.4,device=0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    preflight()
    base.save(OUT/'protocol.json',dict(targets=[1,2,3],training_seed=10,
        additional_training=False,readout='mean',embedding='All16 channels zero',
        requested_loss_rates=[0,.2,.5,.7,.9],patterns=['iid','single_contiguous_block'],mask_seeds=MASK_SEEDS,
        deletion='Remove round(rate*N) packets, capped to retain first and last. No interpolation. iid exact-size random subset, not Bernoulli.',
        masks='Same retained sample indices for every variant; deterministic per ID/mask seed; nested across loss rates',
        variants=dict(gru='Existing GRU without embedding',cfc_real='Existing CfC without embedding; real accumulated retained gaps',
            cfc_constant_input='Same weights as cfc_real; source-training mean delta regardless of gaps',
            cfc_constant_trained='CfC trained without embedding and constant delta; same constant at inference'),
        budget_seconds=1740,budget='Stop between inference batches before30min; only fully completed paired conditions enter summary',
        checkpoint_selection='Existing minimum-target-validation-loss FT checkpoints; no test-based reselection',
        limitations='Seed10 and targets1-3 only, previously inspected tests, original normalization before split. Retained endpoints preserve duration. Additional loss is synthetic; no claim about native loss rate.'))
    status('loading_data');base.OUT=OUT;bundle=base.load_bundle()
    results=[]
    conditions=[('clean',0,0)]+[(pattern,rate,seed) for rate in [.2,.5,.7,.9]
        for pattern in ['iid','block'] for seed in MASK_SEEDS]
    try:
        for target in [1,2,3]:
            refs=references(target);models={};configs={};sources={}
            for kind,path in refs.items():
                cfg=json.loads((path/'config.json').read_text());configs[kind]=cfg
                assert cfg['seed']==10 and cfg['readout']=='mean'
                assert cfg['timing_control']['mode']==('no_embedding_constant' if kind=='constant' else 'no_embedding')
                checkpoint=path/'best_finetuning.pt'
                model=base.Model('gru' if kind=='gru' else 'cfc',readout='mean').cuda()
                model.load_state_dict(torch.load(checkpoint,map_location='cuda')['state']);model.eval();models[kind]=model
                sources[kind]=dict(path=str(path),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            base.save(OUT/f'target_{target:02d}_checkpoints.json',sources)
            splits=json.loads((NIGHT/f'target_{target:02d}/splits.json').read_text());records=splits['target_test']
            truth=np.array([r['label'] for r in records]);indices=[bundle[4][r['id']] for r in records]
            sequences=[bundle[0][i,:bundle[2][i]] for i in indices]
            original_deltas=[bundle[1][i,:bundle[2][i]] for i in indices]
            original_count=sum(len(s) for s in sequences)
            for pattern,rate,seed in conditions:
                if time.monotonic()>deadline or (OUT/'STOP_AFTER_CURRENT').exists():raise BudgetReached()
                status('evaluating',target=target,pattern=pattern,rate=rate,mask_seed=seed,
                    completed_metrics=len(results),elapsed_seconds=time.monotonic()-started)
                kept=[keep_indices(len(s),pattern,rate,seed,r['id']) for s,r in zip(sequences,records)]
                deltas=[retained_deltas(dt,ix) for dt,ix in zip(original_deltas,kept)]
                actual_loss=1-sum(len(ix) for ix in kept)/original_count
                digest=hashlib.sha256()
                for r,ix in zip(records,kept):digest.update(r['id'].encode());digest.update(ix.astype('<i4').tobytes())
                mask_hash=digest.hexdigest();condition_results=[];predictions={}
                with torch.no_grad():
                    for variant in VARIANTS:
                        model=models['gru' if variant=='gru' else 'constant' if variant=='cfc_constant_trained' else 'cfc']
                        predicted=[]
                        for offset in range(0,len(records),64):
                            if time.monotonic()>deadline:raise BudgetReached()
                            batch_indices=range(offset,min(offset+64,len(records)))
                            lengths=np.array([len(kept[i]) for i in batch_indices],dtype=np.int64)
                            x=np.full((len(lengths),int(lengths.max()),370),-1,dtype=np.float32)
                            dt=np.zeros(x.shape[:2],dtype=np.float32)
                            for j,i in enumerate(batch_indices):
                                n=len(kept[i]);x[j,:n]=sequences[i][kept[i]];x[j,:n,:16]=0
                                if variant in ('cfc_constant_input','cfc_constant_trained'):
                                    dt[j,1:n]=configs['constant' if variant=='cfc_constant_trained' else 'cfc']['timing_control']['constant_seconds']
                                else:dt[j,:n]=deltas[i]
                            logits=model(torch.from_numpy(x).cuda(),torch.from_numpy(dt).cuda(),torch.from_numpy(lengths).cuda())
                            assert torch.isfinite(logits).all()
                            predicted.append(logits.argmax(1).cpu().numpy())
                        pred=np.concatenate(predicted);predictions[variant]=pred
                        if pattern=='clean' and variant!='cfc_constant_input':
                            source=refs['gru' if variant=='gru' else 'constant' if variant=='cfc_constant_trained' else 'cfc']
                            with np.load(source/'test_predictions.npz') as old:
                                np.testing.assert_array_equal(truth,old['y_true'])
                                np.testing.assert_array_equal(pred,old['y_pred'])
                        condition_results.append(dict(target=target,variant=variant,pattern=pattern,requested_rate=rate,
                            mask_seed=seed,actual_packet_loss=actual_loss,mask_sha256=mask_hash,samples=len(truth),
                            accuracy=float(accuracy_score(truth,pred)),macro_f1=float(f1_score(truth,pred,average='macro')),
                            confusion_counts=confusion_matrix(truth,pred,labels=np.arange(10)).tolist()))
                name=f't{target:02d}_{pattern}_{int(rate*100):02d}_m{seed}'
                np.savez_compressed(OUT/(name+'.npz'),y_true=truth,sample_ids=np.array([r['id'] for r in records]),
                    retained_indices=np.concatenate(kept).astype(np.int32),retained_offsets=np.r_[0,np.cumsum([len(ix) for ix in kept])],**predictions)
                results+=condition_results
                with (OUT/'metrics.jsonl').open('a') as f:
                    for row in condition_results:f.write(json.dumps(row)+'\n')
                summarize(results)
                print(name,json.dumps({r['variant']:r['accuracy'] for r in condition_results}),flush=True)
            del models;torch.cuda.empty_cache()
    except BudgetReached:
        summarize(results)
        status('stopped_at_budget_or_user_request',completed_metrics=len(results),elapsed_seconds=time.monotonic()-started)
        return
    summarize(results,complete=True)
    status('completed',completed_metrics=len(results),elapsed_seconds=time.monotonic()-started)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
