"""Source-only diagnostics and bounded CfC pretraining study; no target inference."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_nfsfi_validation_comparison as base

OUT=ROOT/'results/nfs_fi/cfc_pretraining_investigation'
BASELINE=ROOT/'results/nfs_fi/validation_gru_cfc_seed10'


def save(name,value):base.save(OUT/name,value)


def status(stage,**kwargs):save('status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def seed():
    np.random.seed(10);torch.manual_seed(10);torch.cuda.manual_seed_all(10)


def scaled_time(dt,lengths,mode,mean_dt):
    if mode=='seconds':return dt
    if mode=='train_mean':return dt/mean_dt
    if mode=='constant_one':
        positions=torch.arange(dt.shape[1],device=dt.device).unsqueeze(0)
        return ((positions>0)&(positions<lengths.unsqueeze(1))).to(dt.dtype)
    raise ValueError(mode)


def evaluate(model,loader,mode,mean_dt,collect=False):
    model.eval();total=correct=0;loss_sum=0.;truth=[];pred=[]
    with torch.no_grad():
        for x,dt,lengths,y in loader:
            x,dt,lengths,y=[a.cuda() for a in (x,dt,lengths,y)]
            logits=model(x,scaled_time(dt,lengths,mode,mean_dt),lengths)
            loss=nn.functional.cross_entropy(logits,nn.functional.one_hot(y,10).float())
            assert torch.isfinite(loss)
            n=len(y);total+=n;correct+=(logits.argmax(1)==y).sum().item();loss_sum+=loss.item()*n
            if collect:truth.append(y.cpu().numpy());pred.append(logits.argmax(1).cpu().numpy())
    result=dict(loss=loss_sum/total,accuracy=correct/total,samples=total)
    if collect:
        from sklearn.metrics import f1_score
        result['macro_f1']=float(f1_score(np.concatenate(truth),np.concatenate(pred),average='macro'))
    return result


def diagnose(model,batch,mode,mean_dt):
    """Local input sensitivity and gate statistics on fixed source-validation data."""
    model.eval();model.zero_grad(set_to_none=True)
    x,dt,lengths,y=[a.cuda() for a in batch]
    x=x.detach().requires_grad_(True)
    used_dt=scaled_time(dt,lengths,mode,mean_dt).detach().requires_grad_(True)
    gates=[];contribution=[];bias=[];step=[0]
    hook=None
    if model.kind=='cfc':
        def trace(cell,args,output):
            features,h,ts=args
            valid=step[0]<lengths;step[0]+=1
            with torch.no_grad():
                encoded=cell.backbone(torch.cat([features,h],1))
                a=cell.time_a(encoded);b=cell.time_b(encoded)
                gates.append(torch.sigmoid(a*ts+b)[valid].detach().cpu().numpy().ravel())
                contribution.append((a*ts)[valid].abs().detach().cpu().numpy().ravel())
                bias.append(b[valid].abs().detach().cpu().numpy().ravel())
        hook=model.model.gru.register_forward_hook(trace)
    logits=model(x,used_dt,lengths)
    loss=nn.functional.cross_entropy(logits,y)
    loss.backward()
    if hook:hook.remove()
    assert torch.isfinite(x.grad).all()
    mass=x.grad.abs().sum(-1).detach().cpu().numpy()
    output=dict(loss=float(loss.detach()),local_sensitivity_note='Absolute input-gradient mass on a fixed balanced20-sample source-validation subset; not proof of recurrent memory.',
        gradient_norms={},last10_packet_gradient_fraction=[],last_quarter_gradient_fraction=[])
    for m,n in zip(mass,lengths.cpu().numpy()):
        total=max(float(m[:n].sum()),1e-30)
        output['last10_packet_gradient_fraction'].append(float(m[max(0,n-10):n].sum()/total))
        output['last_quarter_gradient_fraction'].append(float(m[int(.75*n):n].sum()/total))
        assert np.all(m[n:]==0)
    for key in ['last10_packet_gradient_fraction','last_quarter_gradient_fraction']:
        output[key]=float(np.mean(output[key]))
    for name in ['mlp','gru','fc','classifier']:
        grads=[p.grad.detach() for p in getattr(model.model,name).parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        output['gradient_norms'][name]=float(torch.stack([g.norm()**2 for g in grads]).sum().sqrt())
    if used_dt.grad is not None:
        assert torch.isfinite(used_dt.grad).all()
        output['time_gradient_abs_mean']=float(used_dt.grad.abs().mean())
    if gates:
        g=np.concatenate(gates);c=np.concatenate(contribution);b=np.concatenate(bias)
        output['gate']=dict(mean=float(g.mean()),minimum=float(g.min()),maximum=float(g.max()),
            saturation_fraction=float(np.mean((g<.01)|(g>.99))),
            mean_abs_time_contribution=float(c.mean()),mean_abs_offset=float(b.mean()))
    # Genuine source examples: padded values must not affect selected valid states.
    with torch.no_grad():
        expected=model(x.detach(),used_dt.detach(),lengths)
        changed=x.detach().clone();mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
        changed[mask]=123.
        torch.testing.assert_close(expected,model(changed,used_dt.detach(),lengths),atol=1e-5,rtol=1e-5)
        # Independent per-sequence calls verify batched masking/last-valid selection.
        individual=torch.cat([model(x[i:i+1,:int(lengths[i])].detach(),used_dt[i:i+1,:int(lengths[i])].detach(),lengths[i:i+1]) for i in range(min(4,len(x)))])
        torch.testing.assert_close(expected[:len(individual)],individual,atol=2e-5,rtol=2e-5)
    output['padding_and_individual_sequence_checks']='passed'
    model.zero_grad(set_to_none=True)
    return output


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():raise RuntimeError('Investigation already completed')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.4,device=0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    base.OUT=OUT
    status('loading_data');bundle=base.load_bundle()
    splits=json.loads((BASELINE/'splits.json').read_text())
    source_train=splits['source_train'];source_val=splits['source_val']
    selected=[r for label in range(10) for r in [x for x in source_val if x['label']==label][:2]]
    assert len(selected)==20
    batch=next(iter(DataLoader(base.Samples(selected,bundle),batch_size=20)))
    indices=[bundle[4][r['id']] for r in source_train]
    intervals=np.concatenate([bundle[1][i,1:bundle[2][i]] for i in indices])
    assert np.all(intervals>0)
    mean_dt=float(np.mean(intervals,dtype=np.float64))
    save('time_statistics.json',dict(source='4710 source-training samples only, positive valid intervals',
        count=len(intervals),mean_seconds=mean_dt,median_seconds=float(np.median(intervals)),
        p99_seconds=float(np.quantile(intervals,.99)),max_seconds=float(intervals.max()),first_delta=0))
    cases=[('seconds_lr0003','seconds',.0003),('seconds_lr0001','seconds',.0001),
        ('normalized_lr0003','train_mean',.0003),('constant1_lr0003','constant_one',.0003)]
    save('protocol.json',dict(seed=10,epochs_per_case=50,batch_size=64,optimizer='AdamW',weight_decay=.01,
        cases=[dict(name=n,time_mode=m,learning_rate=lr) for n,m,lr in cases],
        source_train_ids=[r['id'] for r in source_train],source_val_ids=[r['id'] for r in source_val],
        diagnostic_ids=[r['id'] for r in selected],mean_dt_seconds=mean_dt,
        selection='Minimum source-validation loss, no target inference or fine-tuning',
        limitations='One seed; source validation reused for exploratory selection. Original16 time features retained even in constant-cell-time control. Normalized unit is based on training data only.'))
    val_loader=DataLoader(base.Samples(source_val,bundle),batch_size=64,shuffle=False,
        generator=torch.Generator().manual_seed(11))
    diagnostics={}
    for kind in ['gru','cfc']:
        for checkpoint in ['initial','best_pretraining']:
            seed();model=base.Model(kind).cuda()
            if checkpoint!='initial':
                saved=torch.load(BASELINE/kind/'best_pretraining.pt',map_location='cuda');model.load_state_dict(saved['state'])
                current=evaluate(model,val_loader,'seconds',mean_dt)
                history=json.loads((BASELINE/kind/'history.json').read_text())
                expected=next(r for r in history if r['phase']=='pretraining' and r['epoch']==saved['epoch'])
                assert abs(current['loss']-expected['val_loss'])<1e-4
                assert abs(current['accuracy']-expected['val_accuracy'])<1e-8
            # cuDNN eval-mode GRU does not retain backward reserve buffers.
            # Use the differentiable native GRU path for diagnostics only;
            # training and full validation retain their original backend.
            with torch.backends.cudnn.flags(enabled=False):
                diagnostics[kind+'_'+checkpoint]=diagnose(model,batch,'seconds',mean_dt)
            save('baseline_diagnostics.json',diagnostics)
            del model;torch.cuda.empty_cache()
    history=json.loads((BASELINE/'cfc/history.json').read_text())
    best=min((r for r in history if r['phase']=='pretraining'),key=lambda r:r['val_loss'])
    results=[dict(name='baseline_seconds_lr001',learning_rate=.001,time_mode='seconds',**best)]
    for name,mode,lr in cases:
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_case=name);return
        directory=OUT/name;directory.mkdir(exist_ok=True)
        if (directory/'result.json').exists():
            results.append(json.loads((directory/'result.json').read_text()));continue
        if (directory/'metrics.jsonl').exists():raise RuntimeError(f'Existing unfinished case: {name}')
        train=DataLoader(base.Samples(source_train,bundle),batch_size=64,shuffle=True,
            generator=torch.Generator().manual_seed(10))
        val=DataLoader(base.Samples(source_val,bundle),batch_size=64,shuffle=False,
            generator=torch.Generator().manual_seed(11))
        seed();model=base.Model('cfc').cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        best_loss=float('inf');started=time.monotonic()
        for epoch in range(1,51):
            model.train();loss_sum=correct=total=0;gradient_norms=[];begin=time.monotonic()
            for x,dt,lengths,y in train:
                x,dt,lengths,y=[a.cuda() for a in (x,dt,lengths,y)]
                optimizer.zero_grad(set_to_none=True)
                logits=model(x,scaled_time(dt,lengths,mode,mean_dt),lengths)
                loss=nn.functional.cross_entropy(logits,nn.functional.one_hot(y,10).float())
                assert torch.isfinite(loss);loss.backward()
                norms=[p.grad.detach().norm()**2 for p in model.parameters() if p.grad is not None]
                norm=torch.stack(norms).sum().sqrt();assert torch.isfinite(norm)
                gradient_norms.append(float(norm));optimizer.step()
                n=len(y);loss_sum+=loss.item()*n;correct+=(logits.detach().argmax(1)==y).sum().item();total+=n
            metrics=evaluate(model,val,mode,mean_dt)
            row=dict(epoch=epoch,loss=loss_sum/total,accuracy=correct/total,val_loss=metrics['loss'],
                val_accuracy=metrics['accuracy'],gradient_norm_median=float(np.median(gradient_norms)),
                gradient_norm_max=max(gradient_norms),seconds=time.monotonic()-begin)
            if metrics['loss']<best_loss:
                best_loss=metrics['loss'];best_row=row.copy()
                torch.save(dict(state=model.state_dict(),epoch=epoch,time_mode=mode,mean_dt=mean_dt,learning_rate=lr),directory/'best.pt')
            with (directory/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            status('training',case=name,completed_epochs=epoch,total_epochs=50,metrics=row)
            print(name,json.dumps(row),flush=True)
        saved=torch.load(directory/'best.pt',map_location='cuda');model.load_state_dict(saved['state'])
        metrics=evaluate(model,val,mode,mean_dt,collect=True)
        result=dict(name=name,learning_rate=lr,time_mode=mode,seconds=time.monotonic()-started,
            selected=best_row,validation=metrics,diagnostics=diagnose(model,batch,mode,mean_dt))
        base.save(directory/'result.json',result);results.append(result);save('partial_results.json',results)
        del model;torch.cuda.empty_cache()
    def val_loss(result):return result['validation']['loss'] if 'validation' in result else result['val_loss']
    best_case=min(results,key=val_loss)
    save('summary.json',dict(results=results,best_by_source_validation_loss=best_case['name'],
        baseline_diagnostics=diagnostics,no_target_inference=True,
        note='Bounded pretraining study, one seed, unchanged architecture/readout/signals. Does not establish target performance or general time-information benefit.'))
    status('completed',best_case=best_case['name'])


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
