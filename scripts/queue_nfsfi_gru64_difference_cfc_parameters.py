"""GRU64, amplitude differences and fixed CfC training parameters, target1."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import torch

import queue_nfsfi_gru_cfc_training_parameters as queue

queue.OUT=queue.ROOT/'results/nfs_fi/gru64_difference_cfc_parameters_target1'
queue.FEATURE_MODE='amplitude_difference'
queue.INPUT_SIZE=118
queue.PARAMETERS=51914
queue.HIDDEN_SIZE=64
queue.RUN_NAME='gru64'
queue.WORKER_SCRIPT=Path(__file__).resolve()
queue.EXTRA_SOURCES=[Path(__file__).resolve()]


def reference(seed):
    if seed==10:
        return queue.ROOT/'results/nfs_fi/amplitude_differences_target1_seed10/gru_no_time'
    return queue.ROOT/f'results/nfs_fi/amplitude_difference_confirmation_target1/seed_{seed}/gru_no_time'


queue.reference=reference


def reference_config(seed):
    cfg=queue.read(reference(seed)/'config.json')
    if 'full_initial_sha256' not in cfg:
        # Seed10 predates full-state hashes: reconstruct from its frozen runner.
        source=queue.ROOT/'results/nfs_fi/amplitude_differences_target1_seed10/source_snapshot/run_nfsfi_validation_comparison.py'
        spec=importlib.util.spec_from_file_location('nfsfi_legacy_difference_runner',source)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model=old.Model('gru',readout='mean',input_size=118)
        full=hashlib.sha256();common=hashlib.sha256()
        for name,value in model.state_dict().items():
            data=value.detach().numpy().tobytes()
            full.update(name.encode());full.update(data)
            if '.gru.' not in name:common.update(name.encode());common.update(data)
        assert common.hexdigest()==cfg['common_initial_sha256']
        cfg['full_initial_sha256']=full.hexdigest()
    return cfg


queue.reference_config=reference_config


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
