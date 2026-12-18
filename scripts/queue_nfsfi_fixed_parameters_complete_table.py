"""Complete all ten five-target table rows with shared fixed training parameters."""
import argparse
import csv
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
from sklearn.metrics import accuracy_score, f1_score
import run_nfsfi_validation_comparison as base
from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/fixed_parameters_complete_table'
FEATURES=['amplitude','amplitude_difference']
MODELS={'gru64':('gru','no_embedding'), 'cfc_real':('cfc','no_embedding'),
        'cfc_constant':('cfc','no_embedding_constant'),
        'cfc_autoncp':('cfc_autoncp','no_embedding'), 'ltc':('ltc','no_embedding')}
LR=dict(pt_lr=.0001,pt_weight_decay=.001,ft_mlp_lr=.003,ft_temporal_lr=.0009,ft_weight_decay=.001)
base.GPU_MEMORY_FRACTION=.28

def read(p): return json.loads(Path(p).read_text())
def split(t): return ROOT/f'results/nfs_fi/overnight_mean_time/target_{t:02d}/splits.json'
def folder(j): return OUT/j['feature']/f"target_{j['target']:02d}/seed_{j['seed']}"/j['model']
def status(stage,**kw):base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kw))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make_model(j):return base.Model(MODELS[j['model']][0],readout='mean',input_size=117 if j['feature']=='amplitude' else 118)

def initial(j):
    torch.manual_seed(j['seed']);m=make_model(j);full=hashlib.sha256();common=hashlib.sha256()
    for k,v in m.state_dict().items():
        b=v.detach().numpy().tobytes();full.update(k.encode());full.update(b)
        if '.gru.' not in k:common.update(k.encode());common.update(b)
    return dict(full=full.hexdigest(),common=common.hexdigest(),parameters=sum(p.numel() for p in m.parameters()),
                liquid=getattr(m,'liquid_configuration',None))

def matches(c,j,init):
    return (c.get('model')==MODELS[j['model']][0] and c.get('seed')==j['seed']
        and c.get('feature_control',{}).get('mode')==j['feature']
        and c.get('timing_control',{}).get('mode')==MODELS[j['model']][1]
        and c.get('splits_sha256')==digest(split(j['target']))
        and c.get('parameter_count')==init['parameters']
        and c.get('full_initial_sha256')==init['full']
        and c.get('common_initial_sha256')==init['common']
        and c.get('readout')=='mean' and c.get('gru_hidden_size',64)==64
        and c.get('cfc_gate_mode','default')=='default' and c.get('cfc_backbone_units',128)==128
        and c.get('cfc_hidden_size',64)==64 and c.get('pt_epochs')==50 and c.get('ft_epochs')==200
        and c.get('batch_size')==64 and not c.get('packet_loss_augmentation',{}).get('enabled',True)
        and all(c.get(k)==v for k,v in LR.items())
        and (init['liquid'] is None or c.get('recurrent_configuration')==init['liquid']))

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return read(OUT/'plan.json')
    configs=[]
    for p in sorted((ROOT/'results/nfs_fi').rglob('config.json')):
        if OUT in p.parents or 'source_snapshot' in p.parts:continue
        if not (p.parent/'best_finetuning.pt').exists():continue
        if not ((p.parent/'results.json').exists() or (p.parent/'validation_results.json').exists()):continue
        configs.append((p,read(p)))
    jobs=[];cache={}
    for model in MODELS:
        for feature in FEATURES:
            for t in range(1,6):
                for seed in [10,11,12]:
                    j=dict(model=model,feature=feature,target=t,seed=seed)
                    key=(model,feature,seed)
                    if key not in cache:cache[key]=initial(j)
                    ini=cache[key];candidates=[]
                    for p,c in configs:
                        if matches(c,j,ini):
                            complete=(p.parent/'results.json').exists() and (p.parent/'test_predictions.npz').exists()
                            candidates.append((not complete,str(p.parent),p,c))
                    if candidates:
                        _,source,p,c=min(candidates,key=lambda r:(r[0],r[1]))
                        action='reuse_complete' if not candidates[0][0] else 'evaluate_checkpoint'
                        action='reuse_complete' if (Path(source)/'results.json').exists() and (Path(source)/'test_predictions.npz').exists() else 'evaluate_checkpoint'
                        j.update(action=action,source=source,source_config_sha256=digest(p),
                                 source_checkpoint_sha256=digest(Path(source)/'best_finetuning.pt'))
                    else:j.update(action='train',source=None)
                    j['initial']=ini;jobs.append(j)
                    base.save(OUT/'initialization'/f'{model}_{feature}_seed_{seed}_target_{t}.json',
                        dict(common_initial_sha256=ini['common'],splits_sha256=digest(split(t)),note='Untrained initialization reference'))
    files=[Path(__file__).resolve(),ROOT/'scripts/run_nfsfi_validation_comparison.py',ROOT/'scripts/nfsfi_liquid_models.py',
           ROOT/'scripts/queue_nfsfi_gru_cfc_training_parameters.py']
    plan=dict(targets=list(range(1,6)),seeds=[10,11,12],features=FEATURES,models=MODELS,
        learning=LR,epochs=dict(pt=50,ft=200),readout='mean',jobs=jobs,
        counts={a:sum(j['action']==a for j in jobs) for a in ['train','reuse_complete','evaluate_checkpoint']},
        policy='Fixed common absolute learning rates and weight decays for every target/model. No HPO. PT source-val checkpoint; FT target-val checkpoint. Locked reuse plan before any new tests.',
        reuse='Exact full/common initial hashes, split, representation, time mode, size, architecture and optimizer settings. Missing legacy full hashes are not accepted. No choice based on test metrics.',
        limitations='Previously inspected exploratory tests, three seeds share test recordings, overlapping source folds, published amplitude scaling predates splits. NCP wiring fixed. Models not size matched.',
        sha256={str(p.relative_to(ROOT)):digest(p) for p in files+[split(t) for t in range(1,6)]})
    base.save(OUT/'plan.json',plan)
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in files:shutil.copy2(p,snap/p.name)
    return plan

def worker(j):
    path=folder(j);path.mkdir(parents=True,exist_ok=True)
    if j['source']:
        src=Path(j['source']);assert digest(src/'config.json')==j['source_config_sha256']
        assert digest(src/'best_finetuning.pt')==j['source_checkpoint_sha256']
        for name in ['config.json','history.json','validation_results.json']:
            if (src/name).exists():shutil.copy2(src/name,path/name)
        if j['action']=='reuse_complete':
            for name in ['results.json','test_predictions.npz']:shutil.copy2(src/name,path/name)
            return
        shutil.copy2(src/'best_finetuning.pt',path/'best_finetuning.pt')
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.28)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        base.OUT=path.parent;bundle=base.load_bundle();splits=read(split(j['target']))
        timing=base.time_control(bundle,splits,MODELS[j['model']][1]);bundle,features=base.feature_control(bundle,j['feature'])
        cfg=read(path/'config.json');assert timing==cfg['timing_control'] and features==cfg['feature_control']
        m=make_model(j).cuda();ckpt=torch.load(path/'best_finetuning.pt',map_location='cuda');m.load_state_dict(ckpt['state']);m.eval()
        truth=[];prob=[]
        loader=base.DataLoader(base.Samples(splits['target_test'],bundle),batch_size=64,shuffle=False,num_workers=0)
        with torch.no_grad():
            for batch in loader:
                x,dt,l,y=[a.cuda() for a in batch];logits=m(x,dt,l);assert torch.isfinite(logits).all()
                truth.append(y.cpu().numpy());prob.append(logits.softmax(1).cpu().numpy())
        truth=np.concatenate(truth);prob=np.concatenate(prob);pred=prob.argmax(1)
        np.testing.assert_array_equal(truth,[r['label'] for r in splits['target_test']])
        np.savez_compressed(path/'test_predictions.npz',y_true=truth,y_pred=pred,probabilities=prob,sample_ids=np.array([r['id'] for r in splits['target_test']]))
        base.save(path/'results.json',dict(test_accuracy=float(accuracy_score(truth,pred)),test_macro_f1=float(f1_score(truth,pred,average='macro')),
            test_samples=len(truth),completed_pt_epochs=50,completed_ft_epochs=200,best_ft_epoch=ckpt['epoch'],reused_checkpoint=str(src)))
    else:
        base.OUT=path.parent
        base.run(MODELS[j['model']][0],readout='mean',run_name=path.name,seed=j['seed'],
            pt_lr=LR['pt_lr'],pt_weight_decay=LR['pt_weight_decay'],ft_mlp_lr=LR['ft_mlp_lr'],ft_temporal_lr=LR['ft_temporal_lr'],
            splits_override=split(j['target']),time_mode=MODELS[j['model']][1],feature_mode=j['feature'],
            baseline_config=OUT/'initialization'/f"{j['model']}_{j['feature']}_seed_{j['seed']}_target_{j['target']}.json")

def aggregate(plan):
    rows=[]
    for j in plan['jobs']:
        p=folder(j)
        if not (p/'results.json').exists():continue
        cfg=read(p/'config.json');assert matches(cfg,j,j['initial'])
        result=read(p/'results.json');a=np.load(p/'test_predictions.npz')
        records=read(split(j['target']))['target_test']
        np.testing.assert_array_equal(a['sample_ids'],[r['id'] for r in records])
        np.testing.assert_array_equal(a['y_true'],[r['label'] for r in records])
        assert abs(accuracy_score(a['y_true'],a['y_pred'])-result['test_accuracy'])<1e-12
        assert abs(f1_score(a['y_true'],a['y_pred'],average='macro')-result['test_macro_f1'])<1e-12
        rows.append(dict(feature=j['feature'],model=j['model'],target=j['target'],seed=j['seed'],action=j['action'],folder=str(p),result=result))
    table=[]
    for feature in FEATURES:
        for model in MODELS:
            a=[r for r in rows if r['feature']==feature and r['model']==model]
            means={}
            if len(a)==15:
                for metric in ['test_accuracy','test_macro_f1']:
                    per_target=[np.mean([r['result'][metric] for r in a if r['target']==t]) for t in range(1,6)]
                    means[metric]=float(np.mean(per_target))
            table.append(dict(feature=feature,model=model,completed=len(a),planned=15,**means))
    base.save(OUT/'summary.json',dict(completed=len(rows),planned=150,results=rows,table=table))
    with (OUT/'table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['feature','model','completed','planned','test_accuracy','test_macro_f1']);w.writeheader();w.writerows(table)
    labels={'gru64':'GRU64','cfc_real':'CfC, echte Zeit','cfc_constant':'CfC, konstante Zeit','cfc_autoncp':'CfC-AutoNCP','ltc':'LTC'}
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{Feste gemeinsame Trainingsparameter: PT-Lernrate $10^{-4}$, FT-Lernraten $3\cdot10^{-3}$ und $9\cdot10^{-4}$; Weight Decay $10^{-3}$. Mittel ueber drei Seeds je Zielperson, danach fuenf gleich gewichtete Zielpersonen. Angaben in Prozent.}',r'\label{tab:nfsfi_results_overview}',r'\begin{tabular}{llrr}',r'\toprule',r'Eingabe & Modell & Accuracy & Macro-F1 \\',r'\midrule']
    for feature in FEATURES:
        for i,model in enumerate(MODELS):
            row=next(r for r in table if r['feature']==feature and r['model']==model)
            values=[f"{row[k]*100:.2f}".replace('.',',') if k in row else '--' for k in ['test_accuracy','test_macro_f1']]
            label=('Amplitude' if feature=='amplitude' else 'Amplitudendifferenz') if i==0 else ''
            lines.append(f'{label} & {labels[model]} & {values[0]} & {values[1]} '+r'\\')
        if feature==FEATURES[0]:lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'results_table.tex').write_text('\n'.join(lines)+'\n')
    return len(rows)

def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=prepare()
    if prepare_only:print(json.dumps(plan['counts']));return
    assert not (OUT/'queue_status.json').exists(),'Inspect existing queue before restart'
    started=time.monotonic()
    # Copy completed matches before spending GPU time on the missing jobs.
    order=[i for i,j in enumerate(plan['jobs']) if j['action']=='reuse_complete']+[i for i,j in enumerate(plan['jobs']) if j['action']!='reuse_complete']
    for index in order:
        j=plan['jobs'][index]
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_jobs',completed=aggregate(plan));return
        if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError('Less than1GiB free disk reserve')
        if j['action']=='reuse_complete':worker(j);continue
        while free_gpu_mib()<2048:
            status('waiting_for_gpu_memory',job=j,completed=aggregate(plan));time.sleep(15)
            if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_jobs');return
        log=OUT/f'job_{index:03d}.log'
        with log.open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--job',str(index)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            status('running',job=j,child_pid=child.pid,log=str(log),completed=aggregate(plan),planned=150)
            print(json.dumps(dict(event='started',index=index,model=j['model'],feature=j['feature'],target=j['target'],seed=j['seed'],action=j['action'])),flush=True)
            code=child.wait()
        if code:raise RuntimeError(f'Job {index} failed ({code}): {log}')
        print(json.dumps(dict(event='completed',index=index,completed=aggregate(plan))),flush=True)
    status('completed',completed=aggregate(plan),planned=150,elapsed_seconds=time.monotonic()-started)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare-only',action='store_true');p.add_argument('--job',type=int);a=p.parse_args()
    try:
        if a.job is not None:worker(read(OUT/'plan.json')['jobs'][a.job])
        else:main(a.prepare_only)
    except Exception as error:
        if a.job is None:status('failed',error=repr(error))
        raise
