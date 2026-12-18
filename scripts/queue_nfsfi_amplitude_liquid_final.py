"""Extend the five-target normal-amplitude comparison with AutoNCP-CfC and LTC."""
import argparse
from pathlib import Path

import queue_nfsfi_amplitude_main as queue

queue.OUT = queue.ROOT / 'results/nfs_fi/normal_amplitude_liquid_five_targets'
queue.ARCH = {'cfc_autoncp': ('cfc_autoncp', 64, 'no_embedding'),
              'ltc': ('ltc', 64, 'no_embedding')}
queue.STAGES = [('autoncp', ['cfc_autoncp']), ('ltc', ['ltc'])]
queue.PLANNED_TRAININGS = 80
queue.EXPECTED_PARAMETERS = dict(cfc_autoncp=83903, ltc=68106)
queue.WORKER_SCRIPT = Path(__file__).resolve()
queue.EXTRA_SOURCES = [Path(__file__).resolve(), queue.ROOT / 'scripts/nfsfi_liquid_models.py']
queue.MIN_FREE_MIB = 2048
queue.base.GPU_MEMORY_FRACTION = .28


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker')
    args = parser.parse_args()
    try:
        if args.worker:
            job = queue.read(args.worker)
            queue.evaluate(job) if job['task'] == 'evaluate' else queue.train(job)
        else:
            queue.main(args.prepare_only)
    except Exception as error:
        if not args.worker:
            queue.status('failed', error=repr(error))
        raise
