"""GRU64, normal amplitudes and fixed CfC training parameters, target1."""
import argparse
from pathlib import Path

import queue_nfsfi_gru_cfc_training_parameters as queue

queue.OUT=queue.ROOT/'results/nfs_fi/gru64_normal_amplitude_cfc_parameters_target1'
queue.FEATURE_MODE='amplitude'
queue.INPUT_SIZE=117
queue.PARAMETERS=51786
queue.HIDDEN_SIZE=64
queue.RUN_NAME='gru64'
queue.INPUT_DESCRIPTION='117 published domain-scaled amplitudes; no extra zscore, differences, dummy channel, time embedding or loss augmentation'
queue.WORKER_SCRIPT=Path(__file__).resolve()
queue.EXTRA_SOURCES=[Path(__file__).resolve()]


def reference(seed):
    return queue.ROOT/f'results/nfs_fi/amplitude_overnight/raw_amplitude_control/target_01/seed_{seed}/gru_no_time'


queue.reference=reference


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--seed',type=int,choices=queue.SEEDS)
    args=parser.parse_args()
    try:
        if args.seed is not None:queue.train(args.seed)
        else:queue.main(args.prepare_only)
    except Exception as error:
        if args.seed is None:queue.status('failed',error=repr(error))
        raise
