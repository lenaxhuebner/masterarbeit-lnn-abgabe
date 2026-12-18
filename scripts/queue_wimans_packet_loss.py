"""Restore only WiMANS test amplitudes, then evaluate existing native models."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/wimans/packet_loss'


def save(stage,**kwargs):
    path=OUT/'queue_status.json';tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),**kwargs),indent=2));tmp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    script=ROOT/'scripts/evaluate_wimans_packet_loss.py'
    for stage,python,args in [('downloading',sys.executable,['--download-only']),
        ('evaluating',str(ROOT/'data/processed/wimans/env/bin/python'),[])]:
        env = os.environ.copy()
        # Compiled kernels are local cache files, independent of the experiment data.
        env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(Path(tempfile.gettempdir()) / 'lnn-har-wimans-packet-loss'))
        env['TORCHINDUCTOR_COMPILE_THREADS']='1'
        with (OUT/(stage+'.log')).open('a') as log:
            child=subprocess.Popen([python,'-u',str(script),*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            save(stage,child_pid=child.pid)
            code=child.wait()
        if code:raise RuntimeError(f'{stage} failed with exit code{code}; see {OUT}/{stage}.log')
    save('completed')


if __name__=='__main__':
    try:main()
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True);save('failed',error=repr(error));traceback.print_exc();sys.exit(1)
