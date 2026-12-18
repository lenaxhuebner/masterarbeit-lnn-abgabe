"""Run the reduced time-control pilot without a fixed wall-clock deadline."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import queue_nfsfi_time_controls_multi_target as study

OUT=study.OUT


def status(stage,**kwargs):
    study.base.save(OUT/'one_hour_status.json',dict(stage=stage,pid=os.getpid(),**kwargs))


def main():
    own_lock=(OUT/'one_hour.lock').open('w')
    fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((OUT/'one_hour_plan.json').read_text())
    all_jobs=json.loads((OUT/'protocol.json').read_text())['jobs']
    selected=[j for j in all_jobs if j['target'] in plan['targets'] and j['seed']==plan['seed']
              and j['condition'] in plan['conditions']]
    assert len(selected)==6
    lock=(OUT/'queue.lock').open('a')
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            status('waiting_for_current_run',fixed_deadline=False,selected_jobs=[j['id'] for j in selected])
            time.sleep(5)
    # STOP_AFTER_CURRENT applies to the large original queue. This bounded
    # continuation uses its own stop file; never remove the original stop.
    completed=[];failures=[];deferred=[]
    for job in selected:
        if (study.location(job)/'results.json').exists():completed.append(job['id']);continue
        if (OUT/'STOP_ONE_HOUR').exists():
            deferred.append(job['id']);continue
        if (study.location(job)/'metrics.jsonl').exists():
            failures.append(dict(job=job['id'],reason='Unfinished run, refusing overwrite'));continue
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free<3072:
            deferred.append(job['id']);continue
        log_path=OUT/'logs'/(job['id']+'.log')
        with log_path.open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(study.__file__).resolve()),'--job',job['id']],
                cwd=study.ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            status('running',job=job['id'],child_pid=child.pid,fixed_deadline=False,
                completed_jobs=completed,log=str(log_path))
            code=child.wait()
        if code:failures.append(dict(job=job['id'],exit_code=code))
        else:completed.append(job['id'])
        study.aggregate(all_jobs)
    status('completed_bounded_plan',completed_jobs=completed,deferred_jobs=deferred,
        failures=failures,fixed_deadline=False,original_full_queue_remains_stopped=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import traceback
        status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
