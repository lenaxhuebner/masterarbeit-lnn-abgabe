"""Run the existing project MLP/LSTM on the fixed SiMWiSense CNN split."""
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.models.encoder_temporal import EncoderTemporalClassifier
from src.models.encoders.csi_mlp import CSIMLPEncoder
from src.models.lstm import LSTMClassifier
from src.models.cfc import CfCClassifier, AutoNCPCfCClassifier
from src.models.ltc import LTCClassifier

REFERENCE = ROOT / 'results/simwisense/runs/Classroom_m1_242_seed42'
DATA = ROOT / 'data/processed/simwisense/Classroom/m1'
RUN = ROOT / 'results/simwisense/runs/Classroom_m1_242_mlp_lstm_seed42'
ARCHITECTURE = ROOT / 'configs/gjwifi/e1_mlp_lstm_t04_loso_seed1_settings.json'
LEARNING_RATE = .01
MAX_EPOCHS = 15
EARLY_PATIENCE = 10
EARLY_MIN_DELTA = .05
SEED = 42
MODEL = 'lstm'
BENCHMARK = None


def save(name, value):
    path = RUN / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def status(stage, **kwargs):
    save('status.json', dict(stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **kwargs))


class FixedWindowDataset(Dataset):
    """Use exact CNN CSV rows, with no resegmentation or temporal pooling."""
    def __init__(self, rows, cache, timestamps):
        self.rows, self.cache, self.timestamps = rows, cache, timestamps

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if 'source_file' in row:
            key, batch = row['source_file'], int(row['window_index'])
            x = self.cache[key][batch].reshape(50, 484)
            times = self.timestamps[key][batch]
            dt = np.diff(times, prepend=times[0]).astype(np.float32)
            return torch.from_numpy(x), torch.from_numpy(dt), int(row['label']), index
        letter = row['filename'][0]
        batch = int(Path(row['filename']).stem.split('_')[-1])
        x = self.cache[letter][batch].reshape(50, 484)
        times = self.timestamps[letter][batch]
        dt = np.diff(times, prepend=times[0]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(dt), ord(letter) - ord('A'), index


def build_model(settings, model_name=None):
    model_name = MODEL if model_name is None else model_name
    encoder = CSIMLPEncoder(input_size=484, hidden_size=settings['encoder_hidden_size'],
        output_size=settings['encoder_output_size'], num_layers=settings['encoder_num_layers'],
        dropout=settings['encoder_dropout'], activation=settings['encoder_activation'])
    if model_name == 'cfc':
        temporal = CfCClassifier(input_size=settings['encoder_output_size'],
            hidden_size=settings['hidden_size'], num_classes=20, num_layers=1,
            activation='lecun_tanh', backbone_units=32, backbone_layers=2,
            aggregation=settings['lstm_aggregation'],
            classifier_hidden_size=settings['lstm_classifier_hidden_size'],
            classifier_dropout=settings['lstm_classifier_dropout'])
    elif model_name == 'autoncp':
        temporal = AutoNCPCfCClassifier(input_size=settings['encoder_output_size'],
            hidden_size=settings['hidden_size'], num_classes=20,
            sparsity_level=.2, wiring_seed=22222)
    elif model_name == 'ltc':
        temporal = LTCClassifier(input_size=settings['encoder_output_size'],
            hidden_size=settings['hidden_size'], num_classes=20,
            num_layers=1, ode_unfolds=6)
    elif model_name == 'lstm':
        temporal = LSTMClassifier(input_size=settings['encoder_output_size'],
        hidden_size=settings['hidden_size'], num_layers=settings['num_layers'], num_classes=20,
        dropout=settings['temporal_dropout'], activation=settings['activation'],
        aggregation=settings['lstm_aggregation'],
        classifier_hidden_size=settings['lstm_classifier_hidden_size'],
        classifier_dropout=settings['lstm_classifier_dropout'],
            bidirectional=settings['lstm_bidirectional'])
    else:
        raise ValueError(f'Unsupported model: {model_name}')
    return EncoderTemporalClassifier(encoder, temporal)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'metrics.jsonl').exists():
        raise FileExistsError('Refusing to overwrite an existing LSTM run')
    status('loading_data')
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable; refusing an unexpected CPU run')
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    settings = json.loads(ARCHITECTURE.read_text())
    benchmark = REFERENCE if BENCHMARK is None else BENCHMARK
    reference = json.loads((benchmark / 'config.json').read_text())
    expected_hashes = {e['file']: e['sha256'] for e in reference['source_files']}
    cache = {split: {} for split in ['Train', 'Test']}
    times = {split: {} for split in cache}
    source_files = []
    if BENCHMARK is not None:
        shared_x, shared_t = {}, {}
        for entry in reference['source_files']:
            path = ROOT / entry['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
            with np.load(path) as f:
                x, t = f['x'], f['timestamps']
            assert x.dtype == np.float32 and x.shape[1:] == (50,242,2)
            assert np.isfinite(x).all() and np.isfinite(t).all()
            shared_x[entry['file']], shared_t[entry['file']] = x, t
            source_files.append(entry)
        cache = {s:shared_x for s in cache}
        times = {s:shared_t for s in times}
    for letter in ('' if BENCHMARK is not None else 'ABCDEFGHIJKLMNOPQRST'):
        for split in cache:
            path = DATA / f'{letter}_{split}.npz'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == expected_hashes[str(path.relative_to(ROOT))]
            with np.load(path) as f:
                x, timestamps = f['x'], f['timestamps']
            assert x.dtype == np.float32 and x.shape[1:] == (50, 242, 2)
            assert np.isfinite(x).all()
            cache[split][letter], times[split][letter] = x, timestamps
            # Flatten only subcarrier/component axes, preserving each packet.
            flat = x[:2].reshape(-1, 50, 484)
            np.testing.assert_array_equal(flat[..., 0::2], x[:2, ..., 0])
            np.testing.assert_array_equal(flat[..., 1::2], x[:2, ..., 1])
            source_files.append(dict(file=str(path.relative_to(ROOT)), sha256=digest))
        print('LOADED', letter, flush=True)
    datasets, loaders, manifests = {}, {}, {}
    for offset, split in enumerate(['train', 'val', 'test']):
        path = benchmark / split / f'{split}_set.csv'
        with path.open() as f:
            rows = list(csv.DictReader(f))
        original_split = 'Test' if split == 'test' else 'Train'
        assert len(rows) == reference['samples'][split]
        datasets[split] = FixedWindowDataset(rows, cache[original_split], times[original_split])
        loader_rng = torch.Generator().manual_seed(SEED + offset)
        loaders[split] = DataLoader(datasets[split], batch_size=64, shuffle=(split != 'test'),
            drop_last=True, num_workers=0, pin_memory=True, generator=loader_rng)
        assert len(loaders[split]) * 64 == reference['evaluated_full_batches'][split]
        manifests[split] = dict(path=str(path.relative_to(ROOT)),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    model = build_model(settings).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    config = dict(model=f'Existing project CSIMLPEncoder + {type(model.temporal_model).__name__}', model_name=MODEL, seed=SEED,
        temporal_settings=(dict(aggregation=settings['lstm_aggregation']) if MODEL == 'lstm' else
            dict(hidden_size=128, activation='lecun_tanh', backbone_units=32, backbone_layers=2,
                 aggregation=settings['lstm_aggregation']) if MODEL == 'cfc' else
            dict(hidden_size=128, num_layers=1, ode_unfolds=6,
                 aggregation='last hidden state, linear classifier', minimum_elapsed_seconds=1e-6) if MODEL == 'ltc' else
            dict(hidden_size=128, sparsity_level=.2, wiring_seed=22222,
                 aggregation='last motor logits; no attention readout')),
        architecture_source=str(ARCHITECTURE.relative_to(ROOT)), architecture_settings=settings,
        input_shape=[50, 484], components='242 interleaved real/imag pairs per packet',
        classes=20, parameter_count=parameters, batch_size=64, max_epochs=MAX_EPOCHS,
        learning_rate=LEARNING_RATE, optimizer='torch.optim.Adam, betas=(0.9,0.999), eps=1e-7',
        normalization='No added normalization; same float32 inputs as CNN',
        checkpoint='minimum validation loss', early_stopping=dict(min_delta=EARLY_MIN_DELTA, patience=EARLY_PATIENCE),
        reduce_lr=dict(min_delta=.0001, patience=15, factor=.5, min_lr=.0001),
        samples=reference['samples'], evaluated_full_batches=reference['evaluated_full_batches'],
        split_manifests=manifests, source_files=source_files, timestamps='PCAP seconds, first delta=0; ignored by LSTM, used without rescaling by continuous models; LTC clamps elapsed time to 1e-6 seconds',
        torch_version=torch.__version__, device=torch.cuda.get_device_name(0),
        training_note='Learning rate, epoch limit and early stopping recorded explicitly; CNN ReduceLR rules retained. PyTorch model/optimizer and RNG differ from TensorFlow',
        benchmark_source=str(benchmark.relative_to(ROOT)),
        model_source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'src/models/lstm.py', ROOT/'src/models/cfc.py', ROOT/'src/models/ltc.py', ROOT/'src/models/encoder_temporal.py', ROOT/'src/models/encoders/csi_mlp.py']})
    save('config.json', config)
    print('MODEL', parameters, 'parameters', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(.9, .999), eps=1e-7)
    criterion = torch.nn.CrossEntropyLoss()
    best_loss = float('inf')
    early_best, early_wait = float('inf'), 0
    reduce_best, reduce_wait = float('inf'), 0
    history = []
    started = time.monotonic()

    def evaluate(loader, collect=False):
        model.eval()
        loss_sum = correct = count = 0
        truths, predictions, probabilities, row_indices = [], [], [], []
        with torch.inference_mode():
            for x, dt, y, rows in loader:
                x, dt, y = x.to(device, non_blocking=True), dt.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(x, dt)
                loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite validation/test loss')
                n = len(y)
                loss_sum += float(loss) * n
                correct += int((logits.argmax(1) == y).sum())
                count += n
                if collect:
                    truths.append(y.cpu().numpy())
                    predictions.append(logits.argmax(1).cpu().numpy())
                    probabilities.append(logits.softmax(1).cpu().numpy())
                    row_indices.append(rows.numpy())
        metrics = dict(loss=loss_sum/count, accuracy=correct/count, samples=count)
        if collect:
            return metrics, [np.concatenate(v) for v in [truths, predictions, probabilities, row_indices]]
        return metrics

    status('training', completed_epochs=0, total_epochs=MAX_EPOCHS)
    for epoch in range(1, MAX_EPOCHS + 1):
        begin = time.monotonic()
        model.train()
        loss_sum = correct = count = 0
        for x, dt, y, _ in loaders['train']:
            x, dt, y = x.to(device, non_blocking=True), dt.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, dt)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            n = len(y)
            loss_sum += float(loss.detach()) * n
            correct += int((logits.argmax(1) == y).sum())
            count += n
        validation = evaluate(loaders['val'])
        row = dict(epoch=epoch, loss=loss_sum/count, accuracy=correct/count,
                   val_loss=validation['loss'], val_accuracy=validation['accuracy'],
                   lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic()-begin)
        if validation['loss'] < best_loss:
            best_loss = validation['loss']
            torch.save(dict(model_state=model.state_dict(), epoch=epoch,
                            val_loss=best_loss, config=config), RUN/'best_model.pt')
        # Keras EarlyStopping uses a tolerance separately from ModelCheckpoint.
        if validation['loss'] < early_best - EARLY_MIN_DELTA:
            early_best, early_wait = validation['loss'], 0
        else:
            early_wait += 1
        if validation['loss'] < reduce_best - .0001:
            reduce_best, reduce_wait = validation['loss'], 0
        else:
            reduce_wait += 1
            if reduce_wait >= 15:
                optimizer.param_groups[0]['lr'] = max(.0001, optimizer.param_groups[0]['lr']*.5)
                reduce_wait = 0
        history.append(row)
        with (RUN/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        status('training', completed_epochs=epoch, total_epochs=MAX_EPOCHS, metrics=row)
        print(json.dumps(row), flush=True)
        if early_wait >= EARLY_PATIENCE:
            print('EARLY_STOPPING', epoch, flush=True)
            break
    save('history.json', history)
    checkpoint = torch.load(RUN/'best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    status('evaluating', completed_epochs=len(history), best_checkpoint_epoch=checkpoint['epoch'])
    test, arrays = evaluate(loaders['test'], collect=True)
    truth, predicted, probability, rows = arrays
    np.testing.assert_array_equal(rows, np.arange(reference['evaluated_full_batches']['test']))
    if BENCHMARK is None:
        with np.load(REFERENCE/'test_predictions.npz') as original:
            np.testing.assert_array_equal(truth, original['y_true'])
    else:
        expected = [int(r['label']) for r in datasets['test'].rows[:len(truth)]]
        np.testing.assert_array_equal(truth, expected)
    np.savez_compressed(RUN/'test_predictions.npz', y_true=truth, y_pred=predicted,
                        probabilities=probability, test_row_indices=rows)
    labels = list('ABCDEFGHIJKLMNOPQRST')
    for name, normalize in [('counts', None), ('normalized', 'true')]:
        matrix = confusion_matrix(truth, predicted, labels=np.arange(20), normalize=normalize)
        with (RUN/f'test_confusion_{name}.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['true/predicted']+labels)
            writer.writerows([[label]+list(values) for label, values in zip(labels, matrix)])
    result = dict(test_loss=test['loss'], test_accuracy=test['accuracy'],
        test_macro_f1=float(f1_score(truth, predicted, average='macro')),
        test_weighted_f1=float(f1_score(truth, predicted, average='weighted')),
        tested_samples=test['samples'], total_test_samples=len(datasets['test']),
        completed_epochs=len(history), best_checkpoint_epoch=checkpoint['epoch'],
        parameter_count=parameters, seconds=time.monotonic()-started,
        classification_report=classification_report(truth, predicted, labels=np.arange(20),
            target_names=labels, output_dict=True, zero_division=0))
    save('results.json', result)
    cnn = json.loads((REFERENCE/'results.json').read_text())
    if BENCHMARK is None:
        save('comparison.json', dict(model_name=MODEL, cnn_test_accuracy=cnn['test_accuracy'], model_test_accuracy=result['test_accuracy'],
        accuracy_difference_percentage_points=100*(result['test_accuracy']-cnn['test_accuracy']),
        cnn_macro_f1=cnn['test_macro_f1'], model_macro_f1=result['test_macro_f1'],
        exact_same_test_rows_verified=True, exact_same_source_file_hashes_verified=True,
            limitation='One seed, one target person/monitor/room. Own model replaces original CNN; frameworks differ.'))
    else:
        save('comparison.json', dict(model_name=MODEL, benchmark=str(benchmark.relative_to(ROOT)),
            exact_same_source_file_hashes_verified=True, exact_same_test_rows_verified=True,
            limitation='Mixed known rooms and target positions; capped temporal block split, no unseen-subject/room claim. No direct comparison with single-monitor CNN.'))
    status('completed', **{k:v for k,v in result.items() if k!='classification_report'})
    print('RESULT', json.dumps({k:v for k,v in result.items() if k!='classification_report'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--model', choices=['lstm', 'cfc', 'autoncp', 'ltc'], default=MODEL)
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--early-patience', type=int, default=EARLY_PATIENCE)
    parser.add_argument('--early-min-delta', type=float, default=EARLY_MIN_DELTA)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--benchmark-dir', type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.max_epochs <= 0:
        parser.error('Learning rate and epoch limit must be positive and finite')
    if args.early_patience <= 0 or not np.isfinite(args.early_min_delta) or args.early_min_delta < 0:
        parser.error('Early stopping requires positive patience and finite nonnegative min_delta')
    LEARNING_RATE, MAX_EPOCHS, RUN = args.learning_rate, args.max_epochs, args.run_dir.resolve()
    EARLY_PATIENCE, EARLY_MIN_DELTA = args.early_patience, args.early_min_delta
    SEED = args.seed
    MODEL = args.model
    BENCHMARK = args.benchmark_dir.resolve() if args.benchmark_dir else None
    if not 0 <= SEED < 2**32:
        parser.error('Seed must be in [0, 2**32)')
    if (RUN / 'metrics.jsonl').exists():
        parser.error('Refusing to overwrite an existing LSTM run')
    try:
        main()
    except Exception as error:
        RUN.mkdir(parents=True, exist_ok=True)
        status('failed', error=repr(error))
        traceback.print_exc()
        sys.exit(1)
