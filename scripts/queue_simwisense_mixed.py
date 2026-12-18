"""Prepare mixed temporal-block data after LTC, then train LSTM/CfC with 3 seeds."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'results/simwisense/mixed_queue'
BENCHMARK=ROOT/'results/simwisense/mixed_blocks'
DEPENDENCY=ROOT/'results/simwisense/overnight_ltc'


def save(name,value):
    temp=QUEUE/(name+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(QUEUE/name)


def status(stage,**kwargs):
    save('status.json',dict(stage=stage,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**kwargs))


def child(command,log_path,stage,**kwargs):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('a') as log:
        p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        status(stage,child_pid=p.pid,command=command,**kwargs)
        code=p.wait()
    if code:
        raise RuntimeError(f'Child exited {code}; see {log_path}')


def main():
    QUEUE.mkdir(parents=True,exist_ok=True)
    status('waiting_for_queue',dependency=str(DEPENDENCY))
    while True:
        dependency=json.loads((DEPENDENCY/'status.json').read_text())
        if dependency['stage']=='completed':break
        if dependency['stage'] not in ['waiting_for_queue','training']:
            raise RuntimeError(f'LTC dependency failed/stopped: {dependency}')
        try:os.kill(dependency['pid'],0)
        except ProcessLookupError:raise RuntimeError('LTC queue disappeared before completion')
        time.sleep(15)
    if not (BENCHMARK/'config.json').exists():
        child([str(ROOT/'results/deepseg/setup/venv/bin/python'),'-u',
            str(ROOT/'scripts/prepare_simwisense_mixed.py')],QUEUE/'preparation.log','preparing')
    results=[]
    runner=ROOT/'scripts/run_simwisense_lstm.py'
    benchmark=json.loads((BENCHMARK/'config.json').read_text())
    for seed in [42,43,44]:
        for model in ['lstm','cfc']:
            if (QUEUE/'STOP_AFTER_CURRENT').exists():
                status('stopped_between_runs',next_model=model,next_seed=seed);return
            run=ROOT/f'results/simwisense/runs/Mixed_Classroom_Office_3positions_mlp_{model}_seed{seed}'
            if not (run/'results.json').exists():
                run.mkdir(parents=True,exist_ok=True)
                if (run/'metrics.jsonl').exists():raise RuntimeError(f'Unfinished existing run: {run}')
                command=[sys.executable,'-u',str(runner),'--model',model,'--seed',str(seed),
                    '--learning-rate','0.001','--max-epochs','100','--early-patience','20',
                    '--early-min-delta','0.001','--benchmark-dir',str(BENCHMARK),'--run-dir',str(run)]
                (run/'runner_snapshot.py').write_bytes(runner.read_bytes())
                (run/'process.json').write_text(json.dumps(dict(command=command,
                    queue_pid=os.getpid(),runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest()),indent=2))
                child(command,run/'train.log','training',model=model,seed=seed,completed_runs=len(results),total_runs=6)
            assert json.loads((run/'status.json').read_text())['stage']=='completed'
            config=json.loads((run/'config.json').read_text())
            assert config['source_files']==benchmark['source_files']
            assert config['seed']==seed and config['model_name']==model
            result=json.loads((run/'results.json').read_text())
            results.append(dict(model=model,seed=seed,run=str(run.relative_to(ROOT)),**result))
            save('partial_results.json',results)
    summary=dict(runs=results,models={},seeds=[42,43,44],benchmark=str(BENCHMARK.relative_to(ROOT)))
    for model in ['lstm','cfc']:
        group=[r for r in results if r['model']==model]
        summary['models'][model]={metric:dict(mean=statistics.mean(r[metric] for r in group),
            sample_std=statistics.stdev(r[metric] for r in group)) for metric in ['test_accuracy','test_macro_f1']}
    save('summary.json',summary);status('completed',completed_runs=6,total_runs=6)


if __name__=='__main__':
    try:main()
    except Exception as error:
        QUEUE.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
