"""Transfer EHUNAM last/attention/max/weighted-std readout to NFS-Fi."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_nfsfi_validation_comparison as base

ROOT=base.ROOT
OUT=ROOT/'results/nfs_fi/ehunam_readout_seed10'
READOUT='last_attention_max_attention_std'
CASES=[('gru_summary','gru',.001,.01),('cfc_summary','cfc',.0001,.001)]


def status(stage,**kwargs):
    base.save(OUT/'queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def main(case):
    OUT.mkdir(parents=True,exist_ok=True)
    if case:
        name,kind,lr,wd=next(c for c in CASES if c[0]==case)
        base.OUT=OUT
        base.run(kind,readout=READOUT,pt_lr=lr,pt_weight_decay=wd,
            run_name=name,baseline_config=OUT/'gru_summary/config.json')
        return
    if (OUT/'protocol.json').exists():raise RuntimeError('Refusing existing queue')
    base.save(OUT/'protocol.json',dict(seed=10,pt_epochs=50,ft_epochs=200,readout=READOUT,
        reference_implementation=['src/models/lstm.py:LSTMClassifier._summarize_sequence',
                                  'src/models/cfc.py:CfCClassifier._summarize_sequence'],
        source_config='configs/ehunam/final_mlp_cfc_fixed_lr_loso_seeds123_settings.json',
        cases=[dict(name=n,model=k,pt_lr=l,pt_weight_decay=w) for n,k,l,w in CASES],
        summary='Concatenate last valid, attention-weighted mean, masked maximum, sqrt(attention-weighted population variance + 1e-8)',
        head='256->32->32->10; retains original projection after widening first linear',
        finetuning='Unchanged 240train/60val/1057test; replay600; MLP lr .003, recurrent+attention lr .0009; wd .001; projection/classifier frozen',
        selection='Minimum source-validation loss for PT, minimum target-validation loss for FT; no test threshold',
        limitations='One seed/target; official normalization before split retained; previous target test inspected; model-specific tuning budgets; wider head adds parameters'))
    results={}
    for name,_,_,_ in CASES:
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
    previous=ROOT/'results/nfs_fi/readout_comparison_seed10'
    comparison={k:json.loads((previous/(k+'_mean')/'results.json').read_text()) for k in ('gru','cfc')}
    base.save(OUT/'comparison.json',dict(results=results,mean_readout_reference=comparison,
        summary_minus_mean_accuracy={k:results[k+'_summary']['test_accuracy']-comparison[k]['test_accuracy'] for k in comparison}))
    status('completed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=[c[0] for c in CASES])
    args=parser.parse_args()
    try:main(args.case)
    except Exception as error:
        import traceback
        if args.case:base.save(OUT/args.case/'status.json',dict(stage='failed',error=repr(error)))
        else:status('failed',error=repr(error))
        traceback.print_exc()
        sys.exit(1)
