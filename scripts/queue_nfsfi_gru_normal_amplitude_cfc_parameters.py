"""GRU98 with normal amplitudes and fixed CfC training parameters, target1."""
import argparse
from pathlib import Path

import queue_nfsfi_gru_cfc_training_parameters as queue

queue.OUT=queue.ROOT/'results/nfs_fi/gru98_normal_amplitude_cfc_parameters_target1'
queue.FEATURE_MODE='amplitude'
queue.INPUT_SIZE=117
queue.PARAMETERS=76130
queue.INPUT_DESCRIPTION='117 published domain-scaled amplitudes; no extra zscore, differences, dummy channel, time embedding or loss augmentation'
queue.WORKER_SCRIPT=Path(__file__).resolve()
queue.EXTRA_SOURCES=[Path(__file__).resolve()]


def reference(seed):
    root=queue.ROOT/'results/nfs_fi/normal_amplitude_five_targets/target_01'
    return root/'search/gru98_lr1_wd0.01' if seed==10 else root/f'final/seed_{seed}/gru98'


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
