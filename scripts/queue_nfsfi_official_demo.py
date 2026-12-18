"""Download author-demo inputs, wait for idle GPU, then run original GRU demo."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import argparse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/nfs_fi/official_demo'


def status(stage,**kwargs):
    p=OUT/'queue_status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),**kwargs),indent=2));t.replace(p)


def child(command,log,stage,env=None):
    with (OUT/log).open('a') as f:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status(stage,child_pid=p.pid,command=command)
        code=p.wait()
    if code:raise RuntimeError(f'{stage} failed with exit{code}; see {OUT/log}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concurrent',action='store_true')
    parser.add_argument('--existing-download-pid',type=int)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.existing_download_pid:
        status('downloading',child_pid=args.existing_download_pid,adopted=True,concurrent=args.concurrent)
        while True:
            state=json.loads((OUT/'download_status.json').read_text())
            if state['stage']=='completed':break
            if state['stage']=='failed':raise RuntimeError(f'Download failed: {state}')
            try:os.kill(args.existing_download_pid,0)
            except ProcessLookupError:raise RuntimeError('Download process disappeared before completion')
            time.sleep(5)
    else:
        child([sys.executable,'-u',str(ROOT/'scripts/download_nfsfi_official_demo.py')],'download.log','downloading')
    if args.concurrent:
        while True:
            if (OUT/'STOP').exists():status('cancelled');return
            output=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            free=int(output.splitlines()[0].strip())
            if free>=3072:break
            status('waiting_for_gpu_memory',free_mib=free,required_mib=3072);time.sleep(15)
        env=os.environ.copy();env['NFSFI_GPU_MEMORY_FRACTION']='0.4'
        child([str(ROOT/'data/processed/wimans/env/bin/python'),'-u',str(ROOT/'scripts/run_nfsfi_official_demo.py')],'train.log','training_concurrent',env=env)
        status('completed',concurrent=True);return
    status('waiting_for_gpu')
    idle=0
    while idle<3:
        if (OUT/'STOP').exists():status('cancelled');return
        output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        pids=[int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]
        idle=idle+1 if not pids else 0
        status('waiting_for_gpu',busy_pids=pids,idle_checks=idle)
        time.sleep(15)
    child([str(ROOT/'data/processed/wimans/env/bin/python'),'-u',str(ROOT/'scripts/run_nfsfi_official_demo.py')],'train.log','training')
    status('completed')


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
