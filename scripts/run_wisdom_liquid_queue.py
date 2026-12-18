"""Run the authorized WISDOM CfC-NCP and LTC comparisons sequentially."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/wisdom/liquid_comparison"


def save(value):
    temp = OUT / "status.json.tmp"
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(OUT / "status.json")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Queue already launched; inspect existing status")
    venv = ROOT / "results/deepseg/setup/venv"
    site = venv / "lib/python3.11/site-packages"
    env = os.environ.copy()
    env.update({"LD_LIBRARY_PATH": ":".join(str(p) for p in (site / "nvidia").glob("*/lib")) +
                (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""),
                "TF_CPP_MIN_LOG_LEVEL": "2", "TF_FORCE_GPU_ALLOW_GROWTH": "true",
                "TF_NUM_INTEROP_THREADS": "2", "TF_NUM_INTRAOP_THREADS": "2",
                "OMP_NUM_THREADS": "2", "NVIDIA_TF32_OVERRIDE": "0", "PYTHONUNBUFFERED": "1"})
    completed = []
    for temporal, folder in [("cfc_ncp", "cfc_ncp_70_paper100x48_seconds_seed1"),
                             ("ltc", "ltc_70_35_paper100x48_seconds_seed1")]:
        run = ROOT / "results/wisdom/runs" / folder
        run.mkdir(parents=True, exist_ok=True)
        if (run / "launch.json").exists():
            raise RuntimeError("Refusing to overwrite run: " + folder)
        for name in ["run_wisdom_original.py", "wisdom_liquid_tf.py", "prepare_wisdom_liquid_references.py"]:
            shutil.copy2(ROOT / "scripts" / name, run / name.replace(".py", "_snapshot.py"))
        for name in ["environment.txt", "environment.json"]:
            shutil.copy2(ROOT / "results/wisdom/runs/har_rnn_70_35_paper100x48_seed1" / name, run / name)
        command = [str(venv / "bin/python"), "-u", str(ROOT / "scripts/run_wisdom_original.py"),
                   "train", "--variant", "paper_100x48", "--temporal", temporal,
                   "--seed", "1", "--run-dir", str(run)]
        with (run / "train.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            (run / "launch.json").write_text(json.dumps({"pid": process.pid, "command": command,
                "started_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
            save({"stage": "training", "current_model": temporal, "training_pid": process.pid,
                  "queue_pid": os.getpid(), "completed": completed})
            returncode = process.wait()
        completed.append({"model": temporal, "run": folder, "returncode": returncode})
        print(json.dumps(completed[-1]), flush=True)
    save({"stage": "completed" if all(r["returncode"] == 0 for r in completed) else "failed",
          "completed": completed, "queue_pid": os.getpid()})


if __name__ == "__main__":
    main()
