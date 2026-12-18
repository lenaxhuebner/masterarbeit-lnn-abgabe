"""Prepare common validation split, then run GRU and CfC sequentially."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/nfs_fi/validation_gru_cfc_seed10'
PYTHON=ROOT/'data/processed/wimans/env/bin/python'
SCRIPT=ROOT/'scripts/run_nfsfi_validation_comparison.py'


def save(name,value):
    p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)


def status(stage,**kwargs):save('queue_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def child(args,log,stage):
    with (OUT/log).open('a') as f:
        env=os.environ.copy();env['MPLBACKEND']='Agg'
        env['MPLCONFIGDIR']=str(ROOT/'data/processed/nfs_fi/matplotlib_cache')
        p=subprocess.Popen([str(PYTHON),'-u',str(SCRIPT),*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status(stage,child_pid=p.pid,args=args)
        result=p.wait()
    if result:raise RuntimeError(f'{stage} failed: exit{result}; see {OUT/log}')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    child(['--prepare-only'],'preparation.log','preparing')
    results={}
    for kind in ['gru','cfc']:
        if (OUT/'STOP_AFTER_CURRENT').exists():status('stopped_between_runs',next_model=kind);return
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free>=3072:break
            status('waiting_for_gpu_memory',next_model=kind,free_mib=free);time.sleep(15)
        if not (OUT/kind/'results.json').exists():child(['--model',kind],kind+'.log','training_'+kind)
        results[kind]=json.loads((OUT/kind/'results.json').read_text())
        save('partial_results.json',results)
    save('comparison.json',dict(results=results,
        accuracy_difference_cfc_minus_gru=results['cfc']['test_accuracy']-results['gru']['test_accuracy'],
        protocol='Fixed shared target240train/60val/1057test; source4710train/543val; source replay600; seed10; fixed50PT/200FT; checkpoint selection only by validation loss.',
        caveat='One training seed; previously inspected test set. Official domain normalization retained. No WiAnchor reproduction.'))
    status('completed')


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
