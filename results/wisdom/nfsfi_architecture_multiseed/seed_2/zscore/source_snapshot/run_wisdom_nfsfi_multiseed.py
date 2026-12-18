"""Extend all three WISDOM representations/four NFS-Fi models to seeds1,2,3."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
import run_wisdom_nfsfi_architecture as runner
from prepare_wisdom_standardized import ROOT,digest,save

OUT=ROOT/'results/wisdom/nfsfi_architecture_multiseed'
SEEDS=[1,2,3]
NEW_SEEDS=[2,3]
VARIANTS={
 'amplitude':dict(cache='original_code_50x50',mode='amplitude',description='Original clipped amplitudes, no extra z-score or differences',reference='nfsfi_architecture_amplitude_seed1'),
 'zscore':dict(cache='window_zscore_50x50',mode='amplitude_sequence_zscore',description='Own window/channel population z-score; no differences',reference='nfsfi_architecture_zscore_seed1'),
 'differences':dict(cache='amplitude_difference_50x50',mode='amplitude_difference',description='Adjacent original amplitude differences; first vector0; no z-score/time division',reference='nfsfi_architecture_difference_seed1')}
JOBS=[dict(seed=seed,representation=representation) for seed in NEW_SEEDS for representation in VARIANTS]


def group_folder(seed,representation):
    if seed==1:return ROOT/'results/wisdom'/VARIANTS[representation]['reference']
    return OUT/f'seed_{seed}'/representation


def configure(seed,representation):
    info=VARIANTS[representation]
    runner.SEED=seed;runner.DATA=ROOT/'data/processed/wisdom'/info['cache']
    runner.OUT=group_folder(seed,representation)
    runner.CLI_SCRIPT=Path(__file__).resolve();runner.CLI_ARGS=['--seed',str(seed),'--representation',representation]
    runner.FEATURE_MODE=info['mode'];runner.REPRESENTATION=info['description']
    runner.REPORT_TITLE=f'WISDOM: NFS-Fi-Aufbau, {representation}, Seed{seed}'
    runner.REFERENCE_TITLE='Historische Referenz: gleicher Aufbau/Eingabe, Seed1'
    runner.REFERENCE_PATHS={case:group_folder(1,representation)/case/'metrics.json' for case,_,_,_ in runner.CASES}
    runner.REPORT_CAVEAT='Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.'


def state(stage,**extra):
    save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    reference=json.loads((group_folder(1,'differences')/'protocol.json').read_text())
    common_source=['scripts/run_nfsfi_validation_comparison.py','results/nfs_fi/official_demo/source/GRU_model.py']
    for name in common_source:assert digest(ROOT/name)==reference['source_sha256'][name],f'Architecture source changed: {name}'
    checks={};orders={}
    for seed in SEEDS:
        order_loader=DataLoader(TensorDataset(torch.arange(12285)),batch_size=8,shuffle=True,num_workers=0,
                                generator=torch.Generator().manual_seed(seed))
        order=np.concatenate([v[0].numpy() for v in order_loader])
        import hashlib
        orders[seed]=hashlib.sha256(order.tobytes()).hexdigest()
        for representation,info in VARIANTS.items():
            if seed==1:
                protocol=json.loads((group_folder(seed,representation)/'protocol.json').read_text())
                for case,_,_,_ in runner.CASES:assert (group_folder(seed,representation)/case/'verification.json').exists()
            else:
                configure(seed,representation);protocol=runner.prepare();runner.report()
            for key in ['training','architecture','cfc','time','parameter_control']:
                assert protocol[key]==reference[key],(seed,representation,key)
            source=ROOT/'data/processed/wisdom'/info['cache']
            for split in ['train','validation']:
                for suffix in ['y.npy','provenance.npz']:
                    assert digest(source/f'{split}_{suffix}')==digest(ROOT/'data/processed/wisdom/original_code_50x50'/f'{split}_{suffix}')
            checks[f'{seed}/{representation}']={case:{key:protocol['models'][case][key]
                for key in ['parameters','initial_sha256','common_initial_sha256']} for case,_,_,_ in runner.CASES}
    for seed in SEEDS:
        for case,_,_,_ in runner.CASES:
            first=checks[f'{seed}/amplitude'][case]
            assert all(checks[f'{seed}/{r}'][case]==first for r in VARIANTS)
        assert checks[f'{seed}/amplitude']['cfc_real']['initial_sha256']==checks[f'{seed}/amplitude']['cfc_constant']['initial_sha256']
    for case,_,_,_ in runner.CASES:
        assert len({checks[f'{s}/amplitude'][case]['initial_sha256'] for s in SEEDS})==3
    assert len(set(orders.values()))==3
    save(OUT/'paired_preparation_checks.json',dict(passed=True,initializations=checks,
        epoch1_train_order_sha256=orders,same_data_labels_timestamps=True,
        paired_within_seed=True,different_initializations_and_orders_across_seeds=True,test_evaluated=False))
    protocol=dict(seeds=SEEDS,new_seeds=NEW_SEEDS,jobs=JOBS,new_runs=24,total_runs_including_reused=36,
        reused_seed1_paths={r:str(group_folder(1,r)) for r in VARIANTS},variants=VARIANTS,cases=runner.CASES,
        training=reference['training'],data_split='Same12285 training and1365 validation windows for every run',
        checkpoint_selection='Existing validation loss rules; no test evaluation',
        pairing='Same full initialization and training data order per model/seed across all representations; identical full CfC initialization real/constant',
        aggregation='Arithmetic seed mean and sample SD(ddof1); paired real-minus-constant time differences per seed; no seed selection',
        limitations='Three training seeds on one known recording-overlapping split; not three independent test populations or evidence of significance; original global clipping retained',
        source_sha256={name:digest(ROOT/name) for name in common_source+['scripts/run_wisdom_nfsfi_architecture.py','scripts/run_wisdom_nfsfi_multiseed.py']})
    protocol=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:save(OUT/'protocol.json',protocol)


def verify_group(seed,representation):
    folder=group_folder(seed,representation)
    ref=group_folder(seed,'amplitude')
    for case,_,_,_ in runner.CASES:
        assert (folder/case/'verification.json').exists()
        if (ref/case/'initial_state.pt').exists():
            a=torch.load(ref/case/'initial_state.pt',map_location='cpu')
            b=torch.load(folder/case/'initial_state.pt',map_location='cpu')
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    save(folder/'paired_initial_weights_verification.json',dict(passed=True,seed=seed,reference=str(ref),all_four_models=True))


def aggregate():
    rows=[]
    for seed in SEEDS:
        for representation in VARIANTS:
            for case,_,_,_ in runner.CASES:
                folder=group_folder(seed,representation)/case
                if not (folder/'verification.json').exists():continue
                m=json.loads((folder/'metrics.json').read_text())
                rows.append(dict(seed=seed,representation=representation,case=case,
                    accuracy=m['validation_accuracy_sample_weighted'],macro_f1=m['validation_macro_f1'],
                    epochs=m['epochs'],seconds=m['seconds'],selected_epoch=m['early_stopping_best_epoch']))
    groups=[];paired=[]
    for representation in VARIANTS:
        for case,_,_,_ in runner.CASES:
            chosen=[r for r in rows if r['representation']==representation and r['case']==case]
            values={key:dict(mean=float(np.mean([r[key] for r in chosen])),
                sample_sd=float(np.std([r[key] for r in chosen],ddof=1)) if len(chosen)>1 else None) for key in ['accuracy','macro_f1']}
            groups.append(dict(representation=representation,case=case,n=len(chosen),complete=len(chosen)==3,**values))
        for seed in SEEDS:
            a=next((r for r in rows if r['representation']==representation and r['seed']==seed and r['case']=='cfc_real'),None)
            b=next((r for r in rows if r['representation']==representation and r['seed']==seed and r['case']=='cfc_constant'),None)
            if a and b:paired.append(dict(seed=seed,representation=representation,accuracy_pp=100*(a['accuracy']-b['accuracy']),macro_f1_pp=100*(a['macro_f1']-b['macro_f1'])))
    paired_groups=[]
    for representation in VARIANTS:
        selected=[r for r in paired if r['representation']==representation]
        paired_groups.append(dict(representation=representation,n=len(selected),
            **{key:dict(mean=float(np.mean([r[key] for r in selected])),
                 sample_sd=float(np.std([r[key] for r in selected],ddof=1)) if len(selected)>1 else None,
                 positive_seeds=sum(r[key]>0 for r in selected)) for key in ['accuracy_pp','macro_f1_pp']}))
    new_completed=sum(r['seed'] in NEW_SEEDS for r in rows)
    save(OUT/'comparison.json',dict(new_completed=new_completed,planned_new=24,total_completed=len(rows),
        rows=rows,aggregates=groups,paired_time_differences=paired,paired_time_aggregates=paired_groups,
        note='Partial groups marked n/3; sample SD across training seeds only, not independent data splits'))
    text='# WISDOM: NFS-Fi-Aufbau über drei gepaarte Seeds\n\n'
    text+=f'Neue Läufe geprüft: {new_completed}/24; inklusive Seed1 insgesamt {len(rows)}/36. Nur Validierung.\n\n'
    text+='| Eingabe | Modell | Seeds | Accuracy in % | Macro-F1 in % |\n|---|---|---:|---:|---:|\n'
    fmt=lambda v:f"{100*v['mean']:.2f}"+(f" ± {100*v['sample_sd']:.2f}" if v['sample_sd'] is not None else ' (SD fehlt)')
    for r in groups:text+=f"| {r['representation']} | {r['case']} | {r['n']}/3 | {fmt(r['accuracy'])} | {fmt(r['macro_f1'])} |\n"
    text+='\n## Gepaarter Zeitvergleich: echter minus konstanter CfC\n\n| Eingabe | Seeds | Accuracy-Differenz in pp | F1-Differenz in pp |\n|---|---:|---:|---:|\n'
    for r in paired_groups:
        val=lambda key:f"{r[key]['mean']:+.2f}"+(f" ± {r[key]['sample_sd']:.2f}" if r[key]['sample_sd'] is not None else ' (SD fehlt)')
        text+=f"| {r['representation']} | {r['n']}/3 | {val('accuracy_pp')} | {val('macro_f1_pp')} |\n"
    text+='\nMittelwert ± Stichproben-SD(ddof1). Gruppen mit weniger als3 Seeds sind vorläufig. Keine Auswahl des besten Seeds, keine neue Testauswertung oder Signifikanzbehauptung. Trainingseeds variieren auf demselben bekannten Fenstersplit.\n'
    (OUT/'RESULTS.md').write_text(text)
    return new_completed


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();aggregate()
    for job in JOBS:
        seed,representation=job['seed'],job['representation'];folder=group_folder(seed,representation)
        if all((folder/case/'verification.json').exists() for case,_,_,_ in runner.CASES):
            verify_group(seed,representation);aggregate();continue
        if (OUT/'STOP_AFTER_CURRENT').exists():state('stopped_between_groups',next_job=job,completed_new=aggregate());return
        with (OUT/f'seed{seed}_{representation}.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--seed',str(seed),'--representation',representation],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            while True:
                state('running',job=job,child_pid=child.pid,group_status=str(folder/'status.json'),completed_new=aggregate())
                if child.poll() is not None:break
                time.sleep(15)
            code=child.wait()
        if code:raise RuntimeError(f'{job} failed exit{code}; see group log')
        verify_group(seed,representation);aggregate()
    state('completed',completed_new=aggregate())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',type=int,choices=NEW_SEEDS)
    parser.add_argument('--representation',choices=VARIANTS);parser.add_argument('--case',choices=[c[0] for c in runner.CASES])
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if bool(args.seed)!=bool(args.representation):parser.error('--seed and --representation are required together')
    if args.case and args.seed is None:parser.error('--case requires --seed and --representation')
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='dropout option adds dropout after all but last recurrent layer.*')
            warnings.filterwarnings('ignore',message="input's size at dim=.*does not match num_features.*")
            if args.seed:
                configure(args.seed,args.representation)
                if args.prepare_only:runner.prepare();runner.report()
                elif args.case:runner.worker(args.case)
                else:runner.queue()
            elif args.prepare_only:prepare();aggregate()
            else:queue()
    except Exception:
        if args.seed:runner.state('failed',case=args.case,error=traceback.format_exc())
        else:state('failed',error=traceback.format_exc())
        raise
