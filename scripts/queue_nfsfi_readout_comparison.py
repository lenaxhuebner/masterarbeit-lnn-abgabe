"""Fixed-budget last-state versus masked mean readout comparison, seed 10."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/readout_comparison_seed10'
REFERENCE=ROOT/'results/nfs_fi/validation_gru_cfc_seed10'
CASES=[('gru_mean','gru','mean',.001,.01),
       ('cfc_last','cfc','last',.0001,.001),
       ('cfc_mean','cfc','mean',.0001,.001)]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def main(case):
    OUT.mkdir(parents=True,exist_ok=True)
    if case:
        name,kind,readout,lr,wd=next(c for c in CASES if c[0]==case)
        base.OUT=OUT
        base.run(kind,readout=readout,pt_lr=lr,pt_weight_decay=wd,
                 run_name=name,baseline_config=REFERENCE/'gru/config.json')
        return
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Refusing to restart an existing queue')
    base.save(OUT/'protocol.json',dict(seed=10,pt_epochs=50,ft_epochs=200,
        cases=[dict(name=n,model=k,readout=r,pt_lr=l,pt_weight_decay=w) for n,k,r,l,w in CASES],
        gru_last_reference=str(REFERENCE/'gru/results.json'),
        selection='Minimum source-validation loss for PT, minimum target-validation loss for FT',
        finetuning='Unchanged MLP lr .003, recurrent lr .0009, weight decay .001, replay600; projection/classifier frozen',
        pooling='Arithmetic mean of valid recurrent states; padding excluded; no new trainable parameters',
        limitations='One seed; previously inspected target test; official domain normalization before split retained; model-specific PT tuning budgets differ'))
    results={'gru_last':json.loads((REFERENCE/'gru/results.json').read_text())}
    for name,_,_,_,_ in CASES:
        if (OUT/'STOP_AFTER_CURRENT').exists():
            status('stopped_between_runs',next_case=name)
            return
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                '--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',next_case=name,free_mib=free)
            time.sleep(15)
        with (OUT/(name+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--case',name],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status('running',case=name,child_pid=child.pid)
            code=child.wait()
        if code:raise RuntimeError(f'{name} failed: exit {code}; see {name}.log')
        results[name]=json.loads((OUT/name/'results.json').read_text())
        base.save(OUT/'partial_results.json',results)
    differences={kind:results[kind+'_mean']['test_accuracy']-results[kind+'_last']['test_accuracy']
                 for kind in ('gru','cfc')}
    base.save(OUT/'comparison.json',dict(results=results,mean_minus_last_accuracy=differences,
        note='Readout comparisons are paired within architecture; CfC PT settings differ from GRU. One seed, exploratory test.'))
    status('completed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=[c[0] for c in CASES])
    args=parser.parse_args()
    try:
        main(args.case)
    except Exception as error:
        import traceback
        if args.case:base.save(OUT/args.case/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc()
        sys.exit(1)
