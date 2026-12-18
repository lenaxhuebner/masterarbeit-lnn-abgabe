#!/usr/bin/env python3
"""Ten-seed, 80/20 WiMANS single-person activity experiment using native LSTM."""
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/wimans/single_person_lstm'
sys.path.insert(0, str(ROOT))
from src.data.wimans_single_person import prepare_single_person, ACTIVITIES


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[39, 40, 41])
    args = parser.parse_args()
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique')
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torch.nn.utils.rnn import pad_sequence
    from sklearn.metrics import confusion_matrix, classification_report, f1_score

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'train.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'result.json').exists():
            raise FileExistsError('Completed single-person result exists')
        if not torch.cuda.is_available():
            raise RuntimeError('GPU unavailable')
        samples, split = prepare_single_person(ROOT / 'data/raw/wimans/upstream/dataset/annotation.csv')
        if len(samples) != 594 or len(split['train']) != 475 or len(split['test']) != 119:
            raise ValueError('Unexpected subset/split size')
        audit = json.loads((ROOT / 'results/wimans/native_lstm_pilot/raw_manifest.json').read_text())
        audited = {r['label']: r for r in audit['files']}
        for name in samples:
            if not audited[name]['raw_export_exact_match']:
                raise ValueError('Raw packet amplitude audit missing')
            path = ROOT / f'data/raw/wimans/amp/{name}.npy'
            if hashlib.sha256(path.read_bytes()).hexdigest() != audited[name]['amplitude_sha256']:
                raise ValueError(f'Input changed: {name}')
        save(OUT / 'split.json', split)
        save(OUT / 'samples.json', samples)
        model_path = ROOT / 'src/models/wimans_native_lstm.py'
        spec = importlib.util.spec_from_file_location('native_lstm', model_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.set_float32_matmul_precision('high')
        metadata = {
            'started_utc': datetime.now(timezone.utc).isoformat(), 'samples': len(samples),
            'train_samples': 475, 'test_samples': 119, 'validation_samples': 0,
            'seeds': seeds, 'epochs_per_seed': 200, 'batch_size': 16,
            'model': 'BatchNorm(valid packets) -> packed LSTM(270,512) -> Linear(512,9)',
            'input': 'Native packet amplitudes, no pooling/interpolation; no explicit time input',
            'target': 'Activity of sole present person; identity ignored; nine classes including nothing/rest',
            'loss': 'CrossEntropyLoss, unweighted; one class per window',
            'optimizer': 'Adam lr=0.001, weight_decay=0',
            'selection': 'Best test accuracy over epochs; test used for selection as in original protocol',
            'split_policy': 'train_test_split(test_size=0.2, shuffle=True, random_state=39), no stratification/person separation',
            'differences_from_original': ['One-person subset', 'Identity-independent 9-class activity task and cross entropy',
                                          'Native LSTM without pooling, valid-packet BN, batch16 as in previous native run'],
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
            'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
            'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        save(OUT / 'metadata.json', metadata)
        (OUT / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))

        class SingleDataset(Dataset):
            def __init__(self, names):
                self.names = names

            def __len__(self):
                return len(self.names)

            def __getitem__(self, index):
                name = self.names[index]
                array = np.load(ROOT / f'data/raw/wimans/amp/{name}.npy', allow_pickle=False).reshape(-1, 270)
                return torch.from_numpy(array), samples[name]['target']

        def collate(batch):
            x, y = zip(*batch)
            return pad_sequence(x, batch_first=True), torch.tensor([len(a) for a in x]), torch.tensor(y)

        runs = []
        for seed in seeds:
            if (OUT / 'STOP_AFTER_SEED').exists():
                break
            folder = OUT / f'seed_{seed}'
            folder.mkdir(exist_ok=True)
            if (folder / 'result.json').exists():
                result = json.loads((folder / 'result.json').read_text())
                if result['seed'] != seed or result['epochs'] != 200:
                    raise ValueError('Incompatible existing seed')
                runs.append(result)
                continue
            torch.manual_seed(seed)
            model = module.WiMANSNativeLSTM(output_size=9).cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
            criterion = torch.nn.CrossEntropyLoss()
            loaders = {phase: DataLoader(SingleDataset(split[phase]), batch_size=16, shuffle=phase == 'train',
                                        collate_fn=collate, pin_memory=True) for phase in ('train', 'test')}
            history = []
            best = -1.
            start = time.monotonic()
            print(f'Single-person LSTM seed {seed}, repeat {len(runs)+1}/{len(seeds)}', flush=True)
            for epoch in range(1, 201):
                start_epoch = time.monotonic()
                metrics = {'epoch': epoch}
                for phase, loader in loaders.items():
                    model.train(phase == 'train')
                    correct = total = 0
                    loss_sum = 0.
                    actual, predicted = [], []
                    for batch, (x, lengths, y) in enumerate(loader):
                        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                        with torch.set_grad_enabled(phase == 'train'):
                            logits = model(x, lengths)
                            loss = criterion(logits, y)
                            if not torch.isfinite(loss):
                                raise RuntimeError('Non-finite loss')
                            if phase == 'train':
                                optimizer.zero_grad(set_to_none=True)
                                loss.backward()
                                optimizer.step()
                        prediction = logits.detach().argmax(1)
                        correct += int((prediction == y).sum())
                        total += len(y)
                        loss_sum += loss.item() * len(y)
                        if phase == 'test':
                            actual.extend(y.cpu().tolist())
                            predicted.extend(prediction.cpu().tolist())
                        if batch % 10 == 0:
                            save(OUT / 'status.json', {'state': 'training', 'seed': seed, 'repeat': len(runs)+1,
                                                      'repeats': len(seeds), 'epoch': epoch, 'epochs': 200, 'phase': phase,
                                                      'batch': batch+1, 'batches': len(loader), 'completed_repeats': len(runs)})
                    metrics[phase + '_accuracy'] = correct / total
                    metrics[phase + '_loss'] = loss_sum / total
                if metrics['test_accuracy'] > best:
                    best = metrics['test_accuracy']
                    best_epoch = epoch
                    torch.save({k: v.detach().cpu() for k,v in model.state_dict().items()}, folder / 'best_model.pt')
                    np.savez_compressed(folder / 'best_predictions.npz', target=np.array(actual), predicted=np.array(predicted),
                                        labels=np.array(split['test']))
                metrics['seconds'] = time.monotonic() - start_epoch
                history.append(metrics)
                save(folder / 'history.json', history)
                print(json.dumps({'seed': seed, **metrics}), flush=True)
            with np.load(folder / 'best_predictions.npz') as predictions:
                actual, predicted = predictions['target'], predictions['predicted']
                matrix = confusion_matrix(actual, predicted, labels=list(range(9)))
                np.savetxt(folder / 'confusion_counts.csv', matrix, fmt='%d', delimiter=',')
                save(folder / 'classification_report.json', classification_report(actual, predicted, labels=list(range(9)),
                                                                                  target_names=ACTIVITIES, zero_division=0, output_dict=True))
                macro_f1 = f1_score(actual, predicted, labels=list(range(9)), average='macro', zero_division=0)
            result = {'seed': seed, 'epochs': 200, 'best_test_accuracy': best, 'best_epoch': best_epoch,
                      'macro_f1': float(macro_f1), 'seconds': time.monotonic()-start,
                      'peak_gpu_bytes': torch.cuda.max_memory_allocated()}
            save(folder / 'result.json', result)
            runs.append(result)
            save(OUT / 'completed_runs.json', runs)
            save(OUT / 'partial_result.json', {'runs': runs, 'completed_count': len(runs),
                                               'accuracy_mean': statistics.mean(r['best_test_accuracy'] for r in runs)})
            del model, optimizer
            torch.cuda.empty_cache()
        if len(runs) == len(seeds):
            save(OUT / 'result.json', {'runs': runs, 'accuracy': {
                'avg': statistics.mean(r['best_test_accuracy'] for r in runs),
                'std': statistics.pstdev(r['best_test_accuracy'] for r in runs)},
                'macro_f1_mean': statistics.mean(r['macro_f1'] for r in runs),
                'selection': metadata['selection']})
        save(OUT / 'status.json', {'state': 'complete' if len(runs)==len(seeds) else 'stopped_after_seed', 'completed_repeats': len(runs)})


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT / 'status.json', {'state': 'failed', 'error': traceback.format_exc()})
        raise
