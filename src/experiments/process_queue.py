"""Shared process launch for sequential GPU experiment queues."""

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def launch_gpu_task(
    task: str,
    index: int,
    *,
    script: Path,
    root: Path,
    output_dir: Path,
    status: Callable[..., None],
) -> bool:
    """Wait for resources, then run one task; honor STOP_AFTER_CURRENT."""
    while True:
        if (output_dir / "STOP_AFTER_CURRENT").exists():
            return False
        if shutil.disk_usage(root).free < 1024**3:
            raise RuntimeError("Less than1GiB disk reserve")
        free = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0])
        if free >= 3072:
            break
        status("waiting_for_gpu_memory", task=task, index=index, free_mib=free)
        time.sleep(15)
    log_path = output_dir / f"{task}_{index:02d}.log"
    with log_path.open("a") as log:
        child = subprocess.Popen(
            [sys.executable, "-u", str(script.resolve()), "--task", task, "--index", str(index)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        )
        status("running", task=task, index=index, child_pid=child.pid, log=str(log_path))
        print(json.dumps(dict(event="started", task=task, index=index, log=str(log_path))), flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f"{task}/{index} failed with exit{code}; see {log_path}")
    print(json.dumps(dict(event="completed", task=task, index=index)), flush=True)
    return True
