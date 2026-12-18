"""One-seed standardized LSTM/CfC comparison; wait for a working, free GPU."""
import argparse
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from prepare_wisdom_standardized import ROOT,DATA,OUT,SOURCE,digest,save

CASES=[('lstm','lstm','measured'),('cfc_real','cfc','measured'),('cfc_constant','cfc','constant')]
CLI_SCRIPT=Path(__file__).resolve()
FEATURE_LABEL='window z-score'
FEATURE_DESCRIPTION='Own window/channel mean0 and population std1; epsilon1e-8; constant channels zero'
REPORT_TITLE='WISDOM: fensterweise Standardisierung, Seed1'


def baseline_initial(kind):
    folder='har_rnn_70_35_original50x50_mean_lr3e4_seed1' if kind=='lstm' else 'cfc_70_35_original50x50_mean_seconds_lr3e4_seed1'
    return ROOT/'results/wisdom/runs'/folder/'initial_weights.npz'


def state(stage,**extra):
    save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra))


def cpu_check():
    import numpy as np
    import tensorflow as tf
    from wisdom_cfc_tf import build_model,verify_reference
    from run_wisdom_original import build_mean_lstm
    ref=ROOT/'results/wisdom/cfc_setup_50x50/torch_reference_seed1.npz'
    parity=verify_reference(ref)
    x=np.load(DATA/'train_x.npy',mmap_mode='r')[:4].copy()
    with np.load(DATA/'train_provenance.npz') as p:
        all_times=p['local_timestamp_us']
    dt=np.zeros((4,50,1),dtype=np.float32)
    dt[:,1:,0]=np.diff(all_times[:4],axis=1)/1e6
    mean=float((np.diff(all_times,axis=1)/1e6).mean())
    constant=np.zeros_like(dt);constant[:,1:]=mean
    checks={}
    for case,kind,mode in CASES:
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(1)
        model=build_mean_lstm((50,50)) if kind=='lstm' else build_model((50,50),ref,readout='mean')
        with np.load(baseline_initial(kind)) as source:
            model.set_weights([source[f'weight_{i}'] for i in range(len(model.get_weights()))])
        initial=model.get_weights()
        init_digest=hashlib.sha256(b''.join(w.tobytes() for w in initial)).hexdigest()
        inputs=x if kind=='lstm' else {'amplitudes':x,'delta_seconds':dt if mode=='measured' else constant}
        with tf.GradientTape() as tape:
            pred=model(inputs,training=True)
            loss=-tf.reduce_mean(tf.math.log(tf.maximum(pred[:,0],1e-7)))
        grads=tape.gradient(loss,model.trainable_variables)
        assert np.isfinite(pred.numpy()).all() and np.allclose(pred.numpy().sum(1),1,atol=1e-5)
        assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)
        checks[case]={'parameters':model.count_params(),'finite_forward_and_gradients':True,
                      'initial_weight_sha256':init_digest,'preflight_only':True}
    assert checks['cfc_real']['initial_weight_sha256']==checks['cfc_constant']['initial_weight_sha256']
    save(OUT/'cpu_preflight.json',dict(passed=True,tensorflow=tf.__version__,cell_parity=parity,
        cases=checks,training_mean_delta_seconds=mean,scope='Four training windows only; no fitted model or test evaluation'))


def worker(case):
    from run_wisdom_original import train
    _,kind,mode=next(c for c in CASES if c[0]==case)
    folder=OUT/case
    train(folder,1,data_dir=DATA,variant='original_50x50',temporal=kind,readout='mean',
          learning_rate=.0003,time_mode=mode,time_scale='seconds',validation_only=True,
          initial_weights_path=baseline_initial(kind))
    cfg=json.loads((folder/'config.json').read_text())
    manifest=json.loads((DATA/'manifest.json').read_text())
    cfg['feature_control']=manifest.get('feature_control',manifest.get('normalization'))
    cfg['deviations'].append(FEATURE_DESCRIPTION+'; timestamps unchanged')
    if mode=='constant':
        cfg['deviations']=[s.replace('Measured elapsed seconds supplied to both CfC layers',
            'Constant source-training mean seconds supplied to both CfC layers') for s in cfg['deviations']]
    save(folder/'config.json',cfg)


def verify(case):
    import numpy as np
    from sklearn.metrics import accuracy_score,f1_score
    folder=OUT/case;cfg=json.loads((folder/'config.json').read_text());m=json.loads((folder/'metrics.json').read_text())
    assert cfg['seed']==1 and cfg['evaluation_split']=='validation' and m['evaluation_split']=='validation'
    assert cfg['prepared_manifest_sha256']==digest(DATA/'manifest.json')
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert cfg['feature_control']==manifest.get('feature_control',manifest.get('normalization'))
    assert not (folder/'test_predictions.npz').exists()
    kind='lstm' if case=='lstm' else 'cfc'
    with np.load(baseline_initial(kind)) as a,np.load(folder/'initial_weights.npz') as b:
        assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
    truth=np.load(DATA/'validation_y.npy').argmax(1)
    with np.load(folder/'validation_predictions.npz') as p:
        assert np.array_equal(p['truth'],truth)
        assert np.isfinite(p['probabilities']).all() and np.allclose(p['probabilities'].sum(1),1,atol=1e-5)
        assert np.array_equal(p['predicted'],p['probabilities'].argmax(1))
        assert np.isclose(accuracy_score(truth,p['predicted']),m['validation_accuracy_sample_weighted'])
        assert np.isclose(f1_score(truth,p['predicted'],average='macro'),m['validation_macro_f1'])
    if case=='cfc_constant':
        with np.load(OUT/'cfc_real/initial_weights.npz') as a,np.load(folder/'initial_weights.npz') as b:
            assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
    save(folder/'verification.json',dict(passed=True,split='validation',windows=len(truth)))


def report():
    references=list(csv.DictReader((ROOT/'results/wisdom/overnight_50x50/comparison.csv').open()))
    rows=[]
    for case,kind,mode in CASES:
        group='time_ablation' if mode=='constant' else 'four_models'
        condition='constant_seconds' if mode=='constant' else 'measured_seconds'
        ref=next(r for r in references if r['group']==group and r['condition']==condition and r['model']==kind and r['seed']=='1')
        rows.append(dict(case=case,representation='original amplitude',split='validation',
                         accuracy=float(ref['accuracy']),macro_f1=float(ref['macro_f1'])))
        if FEATURE_LABEL!='window z-score':
            reference=ROOT/'results/wisdom/window_zscore_seed1'/case/'metrics.json'
            if reference.exists():
                m=json.loads(reference.read_text())
                rows.append(dict(case=case,representation='window z-score',split='validation',
                    accuracy=m['validation_accuracy_sample_weighted'],macro_f1=m['validation_macro_f1']))
        path=OUT/case/'metrics.json'
        if path.exists():
            m=json.loads(path.read_text())
            rows.append(dict(case=case,representation=FEATURE_LABEL,split='validation',
                             accuracy=m['validation_accuracy_sample_weighted'],macro_f1=m['validation_macro_f1']))
    save(OUT/'comparison.json',dict(rows=rows,seed=1,scope='Same existing validation split; no test evaluation',
        limitations='One exploratory seed, known validation and shared recordings across splits. Prior global clipping retained.'))
    text='# '+REPORT_TITLE+'\n\n'
    text+='Vorhandene Referenzen und neue Modelle mit '+FEATURE_LABEL+'; ausschließlich Validierung.\n\n'
    text+='| Modell | Eingabe | Accuracy | Macro-F1 |\n|---|---|---:|---:|\n'
    for r in rows:text+=f"| {r['case']} | {r['representation']} | {r['accuracy']*100:.2f} % | {r['macro_f1']*100:.2f} % |\n"
    completed=sum((OUT/case/'verification.json').exists() for case,_,_ in CASES)
    text+=f'\nNeue Läufe abgeschlossen und geprüft: {completed}/3. Keine Seedstreuung oder Signifikanzbehauptung.\n'
    (OUT/'RESULTS.md').write_text(text)


def gpu_ready():
    try:
        proc=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                            capture_output=True,text=True,timeout=10)
        if proc.returncode:return False,(proc.stderr or proc.stdout).strip()
        free=int(proc.stdout.splitlines()[0])
        return free>=3072,f'free_memory_mib={free}'
    except Exception as e:return False,repr(e)


def queue():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=dict(cases=CASES,seed=1,data_dir=str(DATA),input_shape=[50,50],learning_rate=.0003,
        readout='mean',batch_size=8,max_epochs=100,early_stopping='Original val_loss rules, patience10, min_delta1e-4, start_epoch5',
        checkpoint_selection='Validation loss; no test evaluation',time_scale='seconds; constant uses training mean',
        normalized_input=FEATURE_DESCRIPTION,
        source_manifest_sha256=digest(DATA/'manifest.json'),runner_sha256=digest(CLI_SCRIPT),
        shared_runner_sha256=digest(Path(__file__)),
        original_trainer_sha256=digest(ROOT/'scripts/run_wisdom_original.py'),
        initial_weights={kind:{'path':str(baseline_initial(kind)),'sha256':digest(baseline_initial(kind))} for kind in ['lstm','cfc']},
        gpu_policy='Wait for healthy driver and at least3072MiB free, recheck every30s',
        limitations='One seed; original recording-overlapping split and original global clipping retained')
    if (OUT/'protocol.json').exists():
        old=json.loads((OUT/'protocol.json').read_text());assert old['source_manifest_sha256']==protocol['source_manifest_sha256']
        if old!=protocol:
            assert not any((OUT/case/'history.csv').exists() for case,_,_ in CASES),'Cannot revise a protocol after training began'
            save(OUT/'protocol.json',protocol)
    else:save(OUT/'protocol.json',protocol)
    report()
    for case,_,_ in CASES:
        if (OUT/case/'verification.json').exists():continue
        while True:
            if (OUT/'STOP_AFTER_CURRENT').exists():state('stopped_between_runs',next_case=case);return
            ready,reason=gpu_ready()
            if ready:break
            state('waiting_for_gpu',next_case=case,reason=reason)
            time.sleep(30)
        if (OUT/case/'metrics.json').exists():verify(case);report();continue
        # Preserve training inputs and exact runner used for the new experiment.
        import shutil
        (OUT/case).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/'scripts/run_wisdom_original.py',OUT/case/'run_wisdom_original_snapshot.py')
        shutil.copyfile(CLI_SCRIPT,OUT/case/'experiment_runner_snapshot.py')
        if CLI_SCRIPT!=Path(__file__).resolve():
            shutil.copyfile(Path(__file__),OUT/case/'run_wisdom_standardized_snapshot.py')
        with (OUT/(case+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(CLI_SCRIPT),'--case',case],
                                   cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state('training',case=case,child_pid=child.pid,log=str(OUT/(case+'.log')))
            code=child.wait()
        if code:raise RuntimeError(f'{case} failed, exit{code}; see {case}.log')
        verify(case);report()
    state('completed',completed_cases=3)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',choices=[c[0] for c in CASES]);p.add_argument('--cpu-check',action='store_true')
    args=p.parse_args()
    try:
        if args.cpu_check:cpu_check()
        elif args.case:worker(args.case)
        else:queue()
    except Exception:
        if not args.cpu_check:state('failed',case=args.case,error=traceback.format_exc())
        raise
