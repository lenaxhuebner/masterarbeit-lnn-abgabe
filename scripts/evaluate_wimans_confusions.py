#!/usr/bin/env python3
"""Evaluate saved pooled/native LSTM and partial native CfC, with absence explicit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.wimans_confusion_metrics import confusion_metrics, LABELS, PREDICTED_LABELS


def main():
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from sklearn.metrics import classification_report
    output = ROOT / 'results/wimans/confusion_matrices'
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / 'data/raw/wimans/upstream/benchmark/wifi_csi'))
    from load_data import load_data_y, encode_data_y
    from model.lstm import LSTMM
    annotations = load_data_y(str(ROOT / 'data/raw/wimans/upstream/dataset/annotation.csv'), ['classroom'], ['5'], ['0', '1', '2', '3', '4', '5'])
    targets = dict(zip(annotations['label'].tolist(), encode_data_y(annotations, 'activity')))
    names = json.loads((ROOT / 'results/wimans/reproduction/split.json').read_text())['test']
    y = np.stack([targets[name] for name in names])
    inputs, intervals = [], []
    for name in names:
        inputs.append(torch.from_numpy(np.load(ROOT / f'data/raw/wimans/amp/{name}.npy').reshape(-1, 270)))
        with np.load(ROOT / f'data/processed/wimans/native_times/{name}.npz') as data:
            intervals.append(torch.from_numpy(data['delta_seconds'].astype(np.float32)))
    models = [('pooled_lstm', range(39, 49)), ('native_lstm', range(39, 49)), ('native_cfc_partial', [39])]
    combined = {}
    for kind, seeds in models:
        folder = output / kind
        folder.mkdir(exist_ok=True)
        counts_all = np.zeros((10, 11), dtype=np.int64)
        presence_all = np.zeros((2, 2), dtype=np.int64)
        records, predictions = [], []
        for seed in seeds:
            if kind == 'pooled_lstm':
                checkpoint = ROOT / f'results/wimans/reproduction/best_repeat_{seed - 39}.pt'
                model = LSTMM((3000, 270), (54,))
            else:
                stem = 'native_cfc' if kind == 'native_cfc_partial' else 'native_lstm'
                checkpoint = ROOT / f'results/wimans/{stem}/seed_{seed}/best_model.pt'
                spec = importlib.util.spec_from_file_location(stem, ROOT / f'src/models/wimans_{stem}.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                model = module.WiMANSNativeCfC() if stem == 'native_cfc' else module.WiMANSNativeLSTM()
            weights = torch.load(checkpoint, map_location='cpu')
            model.load_state_dict({key.replace('_orig_mod.', ''): value for key, value in weights.items()})
            model = model.cuda().eval()
            if kind == 'native_cfc_partial':
                model.layer_cfc = torch.compile(model.layer_cfc)
            chunks = []
            with torch.no_grad():
                for begin in range(0, len(names), 16):
                    batch = inputs[begin:begin + 16]
                    lengths = torch.tensor([len(a) for a in batch])
                    if kind == 'pooled_lstm':
                        x = torch.stack([torch.nn.functional.pad(a, (0, 0, 3000 - len(a), 0)) for a in batch]).cuda()
                        logits = model(x)
                    else:
                        x = pad_sequence(batch, batch_first=True).cuda()
                        if kind == 'native_cfc_partial':
                            dt = pad_sequence(intervals[begin:begin + 16], batch_first=True).cuda()
                            logits = model(x, lengths, dt)
                        else:
                            logits = model(x, lengths)
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f'Non-finite prediction: {kind} {seed}')
                    chunks.append((logits.sigmoid() > .5).cpu().numpy().reshape(-1, 6, 9))
            predicted = np.concatenate(chunks)
            counts, presence, metrics = confusion_metrics(y, predicted)
            if kind == 'native_lstm':
                expected = json.loads((checkpoint.parent / 'result.json').read_text())['best_test_accuracy']
                if abs(metrics['overall_accuracy'] - expected) > 1e-9:
                    raise RuntimeError(f'Checkpoint evaluation mismatch: {kind} {seed}')
            records.append({'seed': seed, **metrics, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
            predictions.append(predicted)
            counts_all += counts
            presence_all += presence
            print(kind, seed, json.dumps(metrics), flush=True)
            del model, weights, x, logits
            torch.cuda.empty_cache()
        np.savez_compressed(folder / 'predictions.npz', targets=y, predicted=np.stack(predictions), seeds=np.array(list(seeds)), labels=np.array(names))
        np.savetxt(folder / 'confusion_counts.csv', counts_all, fmt='%d', delimiter=',', header=','.join(PREDICTED_LABELS), comments='')
        normalized = counts_all / counts_all.sum(1, keepdims=True)
        np.savetxt(folder / 'confusion_normalized.csv', normalized, delimiter=',', header=','.join(PREDICTED_LABELS), comments='')
        np.savetxt(folder / 'presence_counts.csv', presence_all, fmt='%d', delimiter=',')
        mean = {key: float(np.mean([record[key] for record in records])) for key in records[0] if key not in ('seed', 'checkpoint_sha256')}
        flat_y = np.tile(y.reshape(-1, 9), (len(records), 1))
        flat_p = np.concatenate(predictions).reshape(-1, 9)
        active = flat_y.any(1)
        report = classification_report(flat_y[active], flat_p[active], target_names=LABELS[1:], zero_division=0, output_dict=True)
        result = {'seeds': records, 'mean': mean, 'rows': LABELS, 'columns': PREDICTED_LABELS,
                  'activity_report_present_only': report,
                  'note': 'Same 377 test windows repeated across seeds; counts are not independent extra samples. CfC is one incomplete seed, best epoch 35.'}
        (folder / 'metrics.json').write_text(json.dumps(result, indent=2))
        combined[kind] = mean
    (output / 'summary.json').write_text(json.dumps(combined, indent=2))


if __name__ == '__main__':
    main()
