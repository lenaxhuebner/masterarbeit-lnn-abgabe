"""Three single-factor CfC controls, fixed 50 epochs, source validation only."""
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import investigate_nfsfi_cfc as study

base = study.base
OUT = base.ROOT / 'results/nfs_fi/cfc_regularization_investigation'
PREVIOUS = study.OUT
CASES = [('weight_decay_0001', .001, 128),
         ('weight_decay_zero', 0., 128),
         ('backbone_64', .01, 64)]


def save(name, value):
    base.save(OUT / name, value)


def status(stage, **kwargs):
    save('status.json', dict(stage=stage, pid=os.getpid(), **kwargs))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise RuntimeError('Refusing to overwrite an existing experiment')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.4, device=0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    splits = json.loads((study.BASELINE / 'splits.json').read_text())
    reference = json.loads((PREVIOUS / 'seconds_lr0001/result.json').read_text())
    save('protocol.json', dict(seed=10, epochs=50, learning_rate=.0001,
        batch_size=64, optimizer='AdamW', time_mode='native_seconds',
        cases=[dict(name=n, weight_decay=w, backbone_units=b) for n,w,b in CASES],
        reference=str(PREVIOUS / 'seconds_lr0001/result.json'),
        source_train_ids=[r['id'] for r in splits['source_train']],
        source_val_ids=[r['id'] for r in splits['source_val']],
        selection='Minimum source-validation loss; no fine-tuning or target inference',
        limitations='One seed; exploratory reuse of source validation; original domain normalization retained'))
    status('loading_data')
    base.OUT = OUT
    bundle = base.load_bundle()
    selected = [r for label in range(10) for r in
                [x for x in splits['source_val'] if x['label']==label][:2]]
    batch = next(iter(DataLoader(base.Samples(selected,bundle),batch_size=20)))
    results = [reference]
    for name, wd, width in CASES:
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs', next_case=name)
            return
        directory = OUT / name
        directory.mkdir()
        train = DataLoader(base.Samples(splits['source_train'],bundle),batch_size=64,
            shuffle=True,generator=torch.Generator().manual_seed(10))
        val = DataLoader(base.Samples(splits['source_val'],bundle),batch_size=64,
            shuffle=False,generator=torch.Generator().manual_seed(11))
        study.seed()
        model = base.Model('cfc', cfc_backbone_units=width).cuda()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=wd)
        best_loss = float('inf')
        started = time.monotonic()
        # Check finite gradients and valid-state masking before committing to training.
        study.diagnose(model,batch,'seconds',1.)
        for epoch in range(1,51):
            model.train()
            loss_sum=correct=total=0
            begin=time.monotonic()
            for x,dt,lengths,y in train:
                x,dt,lengths,y=[a.cuda() for a in (x,dt,lengths,y)]
                optimizer.zero_grad(set_to_none=True)
                logits=model(x,dt,lengths)
                loss=nn.functional.cross_entropy(logits,nn.functional.one_hot(y,10).float())
                assert torch.isfinite(loss)
                loss.backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                optimizer.step()
                n=len(y)
                loss_sum+=loss.item()*n
                correct+=(logits.detach().argmax(1)==y).sum().item()
                total+=n
            metrics=study.evaluate(model,val,'seconds',1.)
            row=dict(epoch=epoch,loss=loss_sum/total,accuracy=correct/total,
                val_loss=metrics['loss'],val_accuracy=metrics['accuracy'],seconds=time.monotonic()-begin)
            if metrics['loss']<best_loss:
                best_loss=metrics['loss']
                best_row=row.copy()
                torch.save(dict(state=model.state_dict(),epoch=epoch,backbone_units=width,
                    learning_rate=.0001,weight_decay=wd),directory/'best.pt')
            with (directory/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            status('training',case=name,completed_epochs=epoch,total_epochs=50,metrics=row)
            print(name,json.dumps(row),flush=True)
        model.load_state_dict(torch.load(directory/'best.pt',map_location='cuda')['state'])
        result=dict(name=name,learning_rate=.0001,weight_decay=wd,backbone_units=width,
            parameters=sum(p.numel() for p in model.parameters()),selected=best_row,
            seconds=time.monotonic()-started,validation=study.evaluate(model,val,'seconds',1.,collect=True),
            diagnostics=study.diagnose(model,batch,'seconds',1.))
        base.save(directory/'result.json',result)
        results.append(result)
        save('partial_results.json',results)
        del model
        torch.cuda.empty_cache()
    best=min(results,key=lambda r:r['validation']['loss'])
    save('summary.json',dict(results=results,best_by_source_validation_loss=best['name'],no_target_inference=True))
    status('completed',best_case=best['name'])


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        import traceback
        status('failed',error=repr(error))
        traceback.print_exc()
        sys.exit(1)
