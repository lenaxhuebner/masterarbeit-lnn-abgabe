#!/usr/bin/env python3
"""Short GPU benchmark, not a training run or accuracy comparison."""
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/native_cfc_benchmark'


def main():
    import torch
    import numpy as np
    from torch.nn.utils.rnn import pad_sequence
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(39)
    torch.set_float32_matmul_precision('high')
    spec = importlib.util.spec_from_file_location('native_cfc', ROOT / 'src/models/wimans_native_cfc.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    split = json.loads((ROOT / 'results/wimans/reproduction/split.json').read_text())
    # Random but reproducible batches, without changing the running LSTM's RNG.
    generator = np.random.RandomState(39)
    selected = {
        'train': generator.choice(split['train'], size=32, replace=False).tolist(),
        'test': generator.choice(split['test'], size=16, replace=False).tolist(),
    }
    model = module.WiMANSNativeCfC().cuda()
    model.layer_cfc = torch.compile(model.layer_cfc)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.full((54,), 6., device='cuda'))

    def batch(names):
        start = time.monotonic()
        arrays, intervals = [], []
        for name in names:
            a = np.load(ROOT / f'data/raw/wimans/amp/{name}.npy', allow_pickle=False).reshape(-1, 270)
            with np.load(ROOT / f'data/processed/wimans/native_times/{name}.npz') as record:
                dt = record['delta_seconds'].astype(np.float32)
            if len(a) != len(dt):
                raise ValueError('Timestamp/packet mismatch')
            arrays.append(torch.from_numpy(a))
            intervals.append(torch.from_numpy(dt))
        return (pad_sequence(arrays, batch_first=True), torch.tensor([len(x) for x in arrays]),
                pad_sequence(intervals, batch_first=True), time.monotonic() - start)

    def execute(data, training):
        x, lengths, dt, _ = data
        model.train(training)
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.set_grad_enabled(training):
            prediction = model(x.cuda(), lengths, dt.cuda())
            if training:
                # Labels do not affect execution shape; this benchmark measures
                # computation only and never reports these synthetic targets as accuracy.
                target = torch.zeros_like(prediction)
                target[:, 0] = 1
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(prediction, target)
                loss.backward()
                optimizer.step()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite benchmark loss')
        torch.cuda.synchronize()
        return time.monotonic() - start

    # Warm-up includes compiler and first CUDA/autograd allocations; exclude it
    # from steady-state extrapolation and record it separately.
    train_batches = [batch(selected['train'][:16]), batch(selected['train'][16:])]
    test_batch = batch(selected['test'])
    print('Warm-up: native CfC, batch 16, up to 3000 received packets, forward/backward', flush=True)
    torch.cuda.reset_peak_memory_stats()
    warm_train = execute(train_batches[0], True)
    print('Training warm-up seconds:', warm_train, flush=True)
    train_seconds = []
    for index in range(3):
        value = execute(train_batches[index % 2], True)
        train_seconds.append(value)
        print('Training batch seconds:', value, flush=True)
    warm_test = execute(test_batch, False)
    test_seconds = [execute(test_batch, False) for _ in range(3)]
    train_mean = statistics.mean(train_seconds)
    test_mean = statistics.mean(test_seconds)
    io_mean = statistics.mean([x[-1] for x in train_batches] + [test_batch[-1]])
    epoch = math.ceil(1504 / 16) * (train_mean + io_mean) + math.ceil(377 / 16) * (test_mean + io_mean)
    result = {
        'purpose': 'Timing and memory only; no predictive accuracy measured',
        'model': 'Native CfCCell(270,512), backbone128/default/lecun_tanh, BN valid packets, last-state linear54',
        'batch_size': 16, 'pooling': False, 'time_input': 'Actual per-packet intervals converted from seconds to milliseconds',
        'warmup_train_seconds': warm_train, 'warmup_test_seconds': warm_test,
        'train_batch_seconds': train_seconds, 'test_batch_seconds': test_seconds,
        'mean_load_collate_seconds': io_mean, 'estimated_epoch_seconds': epoch,
        'estimated_200_epoch_hours': epoch * 200 / 3600,
        'estimated_10_seed_200_epoch_hours': epoch * 2000 / 3600,
        'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_gpu_bytes': torch.cuda.max_memory_reserved(),
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'compile': 'Cell only',
        'selected_labels': selected,
        'packet_lengths': [[int(v) for v in data[1]] for data in train_batches + [test_batch]],
        'limits': 'Few sampled batches; excludes per-epoch reports/checkpoints and future load changes; no throughput optimization',
    }
    (OUT / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
