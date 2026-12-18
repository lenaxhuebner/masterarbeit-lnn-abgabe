#!/usr/bin/env python3
"""Short, full-split native-packet LSTM feasibility pilot; no temporal pooling."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/native_lstm_pilot'
REFERENCE = ROOT / 'results/wimans/reproduction'
DATA = ROOT / 'data/raw/wimans'
AUDIT = ROOT / 'results/wimans/native_lstm_pilot'


def save_json(name, value):
    temp = OUT / (name + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(OUT / name)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--wait-for-raw', action='store_true')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=39)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--run-kind', choices=['pilot', 'full'], default='pilot')
    parser.add_argument('--model', choices=['LSTM', 'CfC'], default='LSTM')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError('Epochs and batch size must be positive')
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    import numpy as np
    from torch.utils.data import Dataset, DataLoader
    from torch.nn.utils.rnn import pad_sequence
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable')
    model_path = ROOT / ('src/models/wimans_native_cfc.py' if args.model == 'CfC' else 'src/models/wimans_native_lstm.py')
    spec = importlib.util.spec_from_file_location('native_model', model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    model = (module.WiMANSNativeCfC() if args.model == 'CfC' else module.WiMANSNativeLSTM()).cuda()
    if args.model == 'CfC':
        model.layer_cfc = torch.compile(model.layer_cfc)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.full((54,), 6., device='cuda'))
    if args.smoke:
        start = time.monotonic()
        lengths = torch.linspace(2700, 3000, args.batch_size).long()
        signals = torch.rand(args.batch_size, 3000, 270, device='cuda')
        target = torch.zeros(args.batch_size, 54, device='cuda')
        target[:, 0] = 1
        intervals = torch.full((args.batch_size, 3000), .001, device='cuda')
        intervals[:, 0] = 0
        forward = lambda: model(signals, lengths, intervals) if args.model == 'CfC' else model(signals, lengths)
        loss = loss_fn(forward(), target)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = forward()
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Non-finite pilot output')
        torch.cuda.synchronize()
        save_json('smoke.json', {'purpose': 'Synthetic feasibility only; no benchmark accuracy',
                                'batch_size': args.batch_size, 'max_packets': 3000,
                                'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                                'elapsed_seconds': time.monotonic() - start})
        print('Native LSTM forward/backward GPU check passed.', flush=True)
        return
    if (OUT / 'result.json').exists():
        raise FileExistsError('Result exists; refusing to overwrite')
    if args.wait_for_raw:
        save_json('status.json', {'state': 'waiting_for_raw_audit'})
        pid = int((AUDIT / 'prepare.pid').read_text())
        while not (AUDIT / 'raw_manifest.json').exists():
            os.kill(pid, 0)
            if Path(f'/proc/{pid}/stat').read_text().split(')')[1].split()[0] == 'Z':
                raise RuntimeError('Raw preparation stopped; inspect raw_download.log')
            time.sleep(10)
    raw = json.loads((AUDIT / 'raw_manifest.json').read_text())
    amp_manifest = json.loads((REFERENCE / 'dataset_manifest.json').read_text())
    expected = {r['label']: r['sha256'] for r in amp_manifest['files']}
    if len(raw['files']) != 1881 or {r['label'] for r in raw['files']} != set(expected):
        raise RuntimeError('Raw audit incomplete')
    for record in raw['files']:
        if not record['raw_export_exact_match'] or record['amplitude_sha256'] != expected[record['label']]:
            raise RuntimeError('Raw/export audit mismatch')
    # Once all raw files are verified, the numerically identical, existing NPYs
    # avoid parsing 1,881 MATLAB files during every epoch. No packets are pooled.
    sys.path.insert(0, str(DATA / 'upstream/benchmark/wifi_csi'))
    from load_data import load_data_y, encode_data_y
    annotations = load_data_y(str(DATA / 'upstream/dataset/annotation.csv'), ['classroom'], ['5'], ['0', '1', '2', '3', '4', '5'])
    labels = annotations['label'].tolist()
    targets = dict(zip(labels, encode_data_y(annotations, 'activity')))
    split = json.loads((REFERENCE / 'split.json').read_text())
    save_json('split.json', split)

    class PacketDataset(Dataset):
        def __init__(self, names):
            self.names = names

        def __len__(self):
            return len(self.names)

        def __getitem__(self, index):
            label = self.names[index]
            array = np.load(DATA / 'amp' / f'{label}.npy', allow_pickle=False).reshape(-1, 270)
            sample = (torch.from_numpy(array), torch.as_tensor(targets[label].reshape(54), dtype=torch.float32))
            if args.model == 'CfC':
                with np.load(ROOT / f'data/processed/wimans/native_times/{label}.npz') as times:
                    intervals = times['delta_seconds'].astype(np.float32)
                if len(intervals) != len(array):
                    raise ValueError('Packet/timestamp length mismatch')
                return (*sample, torch.from_numpy(intervals))
            return sample

    def collate(batch):
        if args.model == 'CfC':
            signals, y, intervals = zip(*batch)
        else:
            signals, y = zip(*batch)
        collated = (pad_sequence(signals, batch_first=True), torch.stack(y), torch.tensor([len(x) for x in signals]))
        return (*collated, pad_sequence(intervals, batch_first=True)) if args.model == 'CfC' else collated

    train_loader = DataLoader(PacketDataset(split['train']), batch_size=args.batch_size, shuffle=True,
                              pin_memory=True, collate_fn=collate)
    test_loader = DataLoader(PacketDataset(split['test']), batch_size=args.batch_size, shuffle=False,
                             pin_memory=True, collate_fn=collate)
    save_json('metadata.json', {
        'started_utc': datetime.now(timezone.utc).isoformat(), 'purpose': args.run_kind,
        'seed': args.seed, 'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': .001,
        'train_samples': len(split['train']), 'test_samples': len(split['test']),
        'model': args.model,
        'parameters': sum(p.numel() for p in model.parameters()), 'pooling': False,
        'padding': ('BN excludes padding; CfC hidden-state updates masked' if args.model == 'CfC'
                    else 'Right padding for batches only; excluded before BatchNorm and LSTM'),
        'time': ('Original intervals in milliseconds, first dt=0' if args.model == 'CfC'
                 else 'Original timestamps retained; standard LSTM receives only packet order and amplitudes'),
        'input_provenance': 'All NPYs verified equal to abs(raw CSI).astype(float32), every packet, before training',
        'differences_from_original': ['No temporal pooling', 'Batch size 16 instead of 128 (VRAM)',
                                      'Packed variable lengths; BN excludes padding',
                                      f'{args.epochs} epochs, seed {args.seed}',
                                      'CfC cell compiled' if args.model == 'CfC' else 'Eager cuDNN execution'],
        'selection': 'Best test accuracy as in original; no independent validation set',
        'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(), 'compile': 'CfC cell only' if args.model == 'CfC' else False,
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'trainer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'raw_manifest_sha256': hashlib.sha256((AUDIT / 'raw_manifest.json').read_bytes()).hexdigest(),
    })
    (OUT / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    history = []
    best = -1
    start_all = time.monotonic()
    for epoch in range(args.epochs):
        start_epoch = time.monotonic()
        metrics = {}
        for phase, loader in [('train', train_loader), ('test', test_loader)]:
            model.train(phase == 'train')
            correct = total = 0
            loss_sum = 0.
            for batch, data in enumerate(loader):
                signals, y, lengths, *intervals = data
                signals, y = signals.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.set_grad_enabled(phase == 'train'):
                    logits = (model(signals, lengths, intervals[0].cuda(non_blocking=True))
                              if args.model == 'CfC' else model(signals, lengths))
                    loss = loss_fn(logits, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite loss')
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                correct += int(((logits.detach().sigmoid() > .5).reshape(-1, 9) == y.bool().reshape(-1, 9)).all(1).sum())
                total += len(y) * 6
                loss_sum += loss.item() * len(y)
                if batch % 10 == 0:
                    save_json('status.json', {'state': 'training', 'epoch': epoch + 1, 'epochs': args.epochs,
                                              'phase': phase, 'batch': batch + 1, 'batches': len(loader)})
                    print(f'Epoch {epoch + 1}/{args.epochs} {phase} batch {batch + 1}/{len(loader)}', flush=True)
            metrics[phase + '_accuracy'] = correct / total
            metrics[phase + '_loss'] = loss_sum / len(loader.dataset)
        metrics.update(epoch=epoch + 1, seconds=time.monotonic() - start_epoch)
        history.append(metrics)
        if metrics['test_accuracy'] > best:
            best = metrics['test_accuracy']
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, OUT / 'best_model.pt')
        save_json('history.json', history)
        print(json.dumps(metrics), flush=True)
    result = {'purpose': args.run_kind, 'model': args.model, 'seed': args.seed, 'epochs': args.epochs,
              'history': history, 'best_test_accuracy': best, 'total_seconds': time.monotonic() - start_all,
              'peak_gpu_bytes': torch.cuda.max_memory_allocated()}
    save_json('result.json', result)
    save_json('status.json', {'state': 'complete', 'result': str(OUT / 'result.json')})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        OUT.mkdir(parents=True, exist_ok=True)
        save_json('status.json', {'state': 'failed', 'error': traceback.format_exc()})
        raise
