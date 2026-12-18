"""Launch the published CNN training through reviewed TF1-compat copies."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['classification', 'state'], default='classification')
    parser.add_argument('--epochs', type=int, default=1600)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/deepseg/original_split')
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'metrics.jsonl').exists():
        raise RuntimeError('Run already contains metrics; choose a fresh run directory')
    env_dir = ROOT / 'results/deepseg/setup/venv'
    site = env_dir / 'lib/python3.11/site-packages'
    env = os.environ.copy()
    env.update({'LD_LIBRARY_PATH': ':'.join(str(p) for p in (site / 'nvidia').glob('*/lib')),
                'TF_CPP_MIN_LOG_LEVEL': '2', 'PYTHONUNBUFFERED': '1',
                'TF_FORCE_GPU_ALLOW_GROWTH': 'true', 'OMP_NUM_THREADS': '4',
                # Disable Ampere TF32 approximation for the FP32 reference.
                'NVIDIA_TF32_OVERRIDE': '0'})
    folder, script, prefix, lr = (
        ('06Classification_ClassifyActivity', '1train_4_200_30_3_Mat2npy_Weight.py', 'action', '0.006')
        if args.stage == 'classification' else
        ('04Segment_StateInference', '1train_4_200_30_3_Mat2npy_Weight_Segm.py', 'segment', '0.0005'))
    command = [str(env_dir / 'bin/python'), '-u',
               str(ROOT / 'results/deepseg/compat' / folder / script),
               '--dataDir', str(args.data.resolve()),
               '--trainCsi', prefix + 'BaseTrainCsi.mat',
               '--trainLab', prefix + 'BaseTrainLab.mat',
               '--testCsi', prefix + 'TestCsi.mat', '--testLab', prefix + 'TestLab.mat',
               '--lr', lr, '--epochs', str(args.epochs), '--output', str(run / 'checkpoints'),
               '--classes', '10' if args.stage == 'classification' else '4']
    (run / 'checkpoints').mkdir(exist_ok=True)
    config = {'stage': args.stage, 'epochs': args.epochs, 'command': command,
              'source_commit': 'a0f0d115b427f328280c4df4ae7ed2b6be1bac35',
              'tensorflow': '2.15.1 via compat.v1, not original 1.8 binary',
              'batch_size': 16, 'learning_rate': float(lr), 'numpy_seed': 10,
              'classes': 10 if args.stage == 'classification' else 4,
              'class_count_note': 'State model uses 4 outputs as in paper Table II; script default was 10',
              'ema_decay': 0.9999, 'framework_seed': 'Original late tf.set_random_seed retained',
              'split': 'Recording repeats 1-5 train, repeat 6 test',
              'evaluation': 'Original separate test scaler, full batches only, max over test epochs',
              'created_utc': datetime.now(timezone.utc).isoformat()}
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    status = {'stage': 'starting', 'wrapper_pid': os.getpid(), 'completed_epochs': 0,
              'total_epochs': args.epochs}
    (run / 'status.json').write_text(json.dumps(status, indent=2))
    with (run / 'train.log').open('w') as log:
        process = subprocess.Popen(command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT)
        (run / 'process.json').write_text(json.dumps({'wrapper_pid': os.getpid(), 'training_pid': process.pid}))
        returncode = process.wait()
    status = json.loads((run / 'status.json').read_text())
    status.update(stage='completed' if returncode == 0 else 'failed', returncode=returncode,
                  ended_utc=datetime.now(timezone.utc).isoformat())
    (run / 'status.json').write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2), flush=True)
    sys.exit(returncode)


if __name__ == '__main__':
    main()
