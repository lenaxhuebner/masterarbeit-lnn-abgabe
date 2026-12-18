"""Eight paired seed1 runs: same NFS-Fi model, original vs window-zscore WISDOM."""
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
import run_wisdom_nfsfi_architecture as runner
from prepare_wisdom_standardized import ROOT,digest,save

OUT=ROOT/'results/wisdom/nfsfi_architecture_input_comparison_seed1'
BASELINE=ROOT/'results/wisdom/nfsfi_architecture_difference_seed1'
VARIANTS={
    'amplitude':dict(cache='original_code_50x50',folder='nfsfi_architecture_amplitude_seed1',mode='amplitude',
        description='Original clipped WISDOM amplitudes; no extra z-score or differences'),
    'zscore':dict(cache='window_zscore_50x50',folder='nfsfi_architecture_zscore_seed1',mode='amplitude_sequence_zscore',
        description='Per-window/channel population z-score of original clipped amplitudes; no differences')}


def configure(variant):
    info=VARIANTS[variant]
    runner.DATA=ROOT/'data/processed/wisdom'/info['cache']
    runner.OUT=ROOT/'results/wisdom'/info['folder']
    runner.CLI_SCRIPT=Path(__file__).resolve();runner.CLI_ARGS=['--representation',variant]
    runner.FEATURE_MODE=info['mode'];runner.REPRESENTATION=info['description']
    runner.REPORT_TITLE='WISDOM: NFS-Fi-Aufbau auf '+('Original-Amplituden' if variant=='amplitude' else 'Fenster-Z-Score')
    runner.REFERENCE_TITLE='Referenz: derselbe NFS-Fi-Aufbau auf Amplitudendifferenzen'
    runner.REPORT_CAVEAT='Gleicher NFS-Fi-Aufbau, gleiche Anfangsgewichte und WISDOM-Trainingsparameter; nur die Eingabedarstellung unterscheidet sich. Ein explorativer Seed mit bekannter Validierung und aufnahmeüberlappendem Split.'
    runner.REFERENCE_PATHS={case:BASELINE/case/'metrics.json' for case,_,_,_ in runner.CASES}


def state(stage,**extra):
    save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((BASELINE/'protocol.json').read_text())
    checks={}
    for variant,info in VARIANTS.items():
        configure(variant);new=runner.prepare();runner.report()
        for case,_,_,_ in runner.CASES:
            assert (BASELINE/case/'verification.json').exists()
            for key in ['parameters','initial_sha256','common_initial_sha256']:
                assert new['models'][case][key]==old['models'][case][key],(variant,case,key)
        for key in ['training','architecture','cfc','time','parameter_control']:
            assert new[key]==old[key],(variant,key)
        # Data identities must match the completed difference comparison exactly.
        for split in ['train','validation']:
            for suffix in ['y.npy','provenance.npz']:
                assert digest(runner.DATA/f'{split}_{suffix}')==digest(ROOT/'data/processed/wisdom/amplitude_difference_50x50'/f'{split}_{suffix}')
        checks[variant]=dict(passed=True,same_initial_weights_for_all_four_models=True,
            same_training_configuration=True,labels_and_timestamps_byte_identical=True,
            data_dir=str(runner.DATA),protocol_sha256=digest(runner.OUT/'protocol.json'))
    save(OUT/'paired_input_checks.json',dict(passed=True,representations=checks,
        baseline=str(BASELINE),only_deliberate_difference='Input amplitude representation',test_evaluated=False))
    protocol=dict(seed=1,planned_new_runs=8,representations=VARIANTS,cases=runner.CASES,
        baseline=str(BASELINE),same_initial_weights=True,same_splits_and_times=True,
        training=old['training'],evaluation='Existing validation only; no test evaluation',
        normalization='Own full-window/channel mean and population std, epsilon1e-8, constant channels zero',
        original_amplitude='Original clipping retained; not unprocessed complex CSI',
        no_new_preprocessing=True,limitations='One exploratory seed, known validation and recording-overlapping split; original all-data clipping retained',
        runner_sha256=digest(Path(__file__)),shared_runner_sha256=digest(ROOT/'scripts/run_wisdom_nfsfi_architecture.py'))
    protocol=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists():
        old=json.loads((OUT/'protocol.json').read_text())
        if old!=protocol:
            assert not any(list((ROOT/'results/wisdom'/info['folder']).glob('*/history.csv')) for info in VARIANTS.values()),'Cannot revise protocol after training began'
            for key in old:
                if key not in ['runner_sha256','shared_runner_sha256']:assert old[key]==protocol[key],key
            save(OUT/'protocol.json',protocol)
    else:save(OUT/'protocol.json',protocol)


def aggregate():
    rows=[];new_completed=0
    all_paths=[('differences',BASELINE)]+[(v,ROOT/'results/wisdom'/info['folder']) for v,info in VARIANTS.items()]
    for representation,path in all_paths:
        for case,_,_,_ in runner.CASES:
            if not (path/case/'verification.json').exists():continue
            m=json.loads((path/case/'metrics.json').read_text())
            rows.append(dict(representation=representation,case=case,accuracy=m['validation_accuracy_sample_weighted'],
                macro_f1=m['validation_macro_f1'],parameters=m['parameters'],epochs=m['epochs'],
                selected_epoch=m['early_stopping_best_epoch'],seconds=m['seconds']))
            if representation!='differences':new_completed+=1
    save(OUT/'comparison.json',dict(rows=rows,new_completed=new_completed,planned_new=8,seed=1,
        scope='All rows same NFS-Fi architecture, initial weights, WISDOM split/training; validation only'))
    text='# WISDOM: NFS-Fi-Aufbau und drei Amplitudendarstellungen\n\n'
    text+=f'Neue Läufe abgeschlossen und geprüft: {new_completed}/8; vier abgeschlossene Differenzreferenzen. Seed1, nur Validierung.\n\n'
    text+='| Eingabe | Modell | Accuracy | Macro-F1 | Parameter |\n|---|---|---:|---:|---:|\n'
    for r in rows:text+=f"| {r['representation']} | {r['case']} | {r['accuracy']*100:.2f} % | {r['macro_f1']*100:.2f} % | {r['parameters']} |\n"
    text+='\nOriginal-Amplituden enthalten das bisherige Clipping. Z-Score ist fenster-/kanalweise; Differenzen ohne Zeitdivision. Keine neue Parametersuche oder Testauswertung. Ein Seed und bekannte Validierung begrenzen die Aussage.\n'
    (OUT/'RESULTS.md').write_text(text)
    return new_completed


def verify_against_baseline(variant):
    configure(variant)
    for case,_,_,_ in runner.CASES:
        a=torch.load(BASELINE/case/'initial_state.pt',map_location='cpu')
        b=torch.load(runner.OUT/case/'initial_state.pt',map_location='cpu')
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    save(runner.OUT/'paired_initial_weights_verification.json',dict(passed=True,all_four_models=True,baseline=str(BASELINE)))


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();aggregate()
    for variant,info in VARIANTS.items():
        path=ROOT/'results/wisdom'/info['folder']
        if all((path/case/'verification.json').exists() for case,_,_,_ in runner.CASES):
            verify_against_baseline(variant);aggregate();continue
        if (OUT/'STOP_AFTER_CURRENT').exists():state('stopped_between_representations',next_representation=variant);return
        with (OUT/f'{variant}_queue.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--representation',variant],
                                   cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state('running',representation=variant,child_pid=child.pid,representation_status=str(path/'status.json'),completed_new=aggregate())
            while child.poll() is None:
                time.sleep(15)
                state('running',representation=variant,child_pid=child.pid,representation_status=str(path/'status.json'),completed_new=aggregate())
            code=child.wait()
        if code:raise RuntimeError(f'{variant} failed, exit{code}; see {variant}_queue.log')
        verify_against_baseline(variant);aggregate()
    state('completed',completed_new=aggregate())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--representation',choices=VARIANTS);parser.add_argument('--case',choices=[c[0] for c in runner.CASES])
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.case and not args.representation:parser.error('--case requires --representation')
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='dropout option adds dropout after all but last recurrent layer.*')
            warnings.filterwarnings('ignore',message="input's size at dim=.*does not match num_features.*")
            if args.representation:
                configure(args.representation)
                if args.prepare_only:runner.prepare();runner.report()
                elif args.case:runner.worker(args.case)
                else:runner.queue()
            elif args.prepare_only:prepare();aggregate()
            else:queue()
    except Exception:
        if args.representation:runner.state('failed',case=args.case,error=traceback.format_exc())
        else:state('failed',error=traceback.format_exc())
        raise
