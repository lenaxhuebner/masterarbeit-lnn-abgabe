"""Reproduce the published same-environment/monitor 20-class CNN baseline.

Use the original model, training function, callbacks and Sequence classes.
Replace only per-window MAT disk reads with a lossless prepared-array cache.
"""
from datetime import datetime, timezone
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simwisense'
SRC = ROOT / 'results/dataset_search/after_wimans/round3/SiMWiSense/Python_Code'
DATA = ROOT / 'data/processed/simwisense/Classroom/m1'
RUN = OUT / 'runs/Classroom_m1_242_seed42'


def save_status(stage, **kwargs):
    value = dict(stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **kwargs)
    tmp = RUN / 'status.json.tmp'
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(RUN / 'status.json')


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'metrics.jsonl').exists():
        raise RuntimeError('Existing training metrics; refusing to overwrite run')
    save_status('loading_data')
    # Configure dynamically linked CUDA libraries before importing TensorFlow.
    site = Path(sys.prefix) / 'lib/python3.11/site-packages'
    if os.environ.get('SIMWISENSE_CUDA_READY') != '1':
        os.environ.update(LD_LIBRARY_PATH=':'.join(str(p) for p in (site / 'nvidia').glob('*/lib')),
                          SIMWISENSE_CUDA_READY='1', TF_CPP_MIN_LOG_LEVEL='2',
                          XLA_FLAGS='--xla_gpu_cuda_data_dir=' + str(site / 'nvidia/cuda_nvcc'),
                          NVIDIA_TF32_OVERRIDE='0', OMP_NUM_THREADS='4', MPLBACKEND='Agg')
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve())])
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpu = tf.config.list_physical_devices('GPU')
    if not gpu:
        raise RuntimeError('GPU unavailable; refusing unexpected long CPU training')
    for device in gpu:
        tf.config.experimental.set_memory_growth(device, True)
    np.random.seed(42)
    tf.random.set_seed(42)
    sys.path.insert(0, str(SRC))
    # Remove a single unused sklearn import removed in current sklearn.
    # The model and train_model implementations remain unchanged otherwise.
    source = (SRC / 'baseline_fine_grained.py').read_text()
    adapted = source.replace('from sklearn.metrics import plot_confusion_matrix\n', '')
    destination = RUN / 'baseline_fine_grained_compat.py'
    destination.write_text(adapted)
    (RUN / 'compatibility.patch').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), adapted.splitlines(True),
        fromfile='original/baseline_fine_grained.py', tofile=destination.name)))
    spec = importlib.util.spec_from_file_location('simwisense_baseline', destination)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    import dataGenerator as generator
    cache, samples, split_rows, files_meta = {}, {}, {s: [] for s in ['train', 'val', 'test']}, []
    # Independent fixed generator because the public CSV builder has no seed.
    split_rng = np.random.RandomState(42)
    labels = list('ABCDEFGHIJKLMNOPQRST')
    for letter in labels:
        for original_split in ['Train', 'Test']:
            path = DATA / f'{letter}_{original_split}.npz'
            with np.load(path) as file:
                x = file['x']
                packet_starts = file['raw_packet_start']
                times = file['timestamps']
            if x.ndim != 4 or x.shape[1:] != (50, 242, 2) or not np.isfinite(x).all():
                raise RuntimeError('Unexpected prepared input: ' + str(path))
            cache[(original_split, letter)] = x
            samples[(original_split, letter)] = (packet_starts, times)
            # Canonical filename order; original os.walk enumeration is not fixed.
            for i in sorted(range(len(x)), key=lambda i: f'batch_{i}.mat'):
                row = {'filename': f'{letter}_batch/batch_{i}.mat', 'label': letter}
                split = ('train' if split_rng.rand() < .8 else 'val') if original_split == 'Train' else 'test'
                split_rows[split].append(row)
            files_meta.append(dict(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   windows=len(x), first_time=float(times[0, 0]), last_time=float(times[-1, -1])))
        train_packets = samples[('Train', letter)][0]
        test_packets = samples[('Test', letter)][0]
        if train_packets[-1] + 49 >= test_packets[0]:
            raise RuntimeError('Train/test packet overlap')
        print('LOADED', letter, 'Train', len(cache[('Train', letter)]), 'Test', len(cache[('Test', letter)]), flush=True)
    for split, rows in split_rows.items():
        folder = RUN / split
        folder.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / f'{split}_set.csv', index=False)

    original_read_mat = generator.read_mat
    def read_cached(directory, filename, subcarriers):
        letter = filename[0]
        index = int(Path(filename).stem.split('_')[-1])
        original_split = 'Test' if Path(directory).name == 'test' else 'Train'
        return cache[(original_split, letter)][index, :, :subcarriers, :], labels.index(letter)
    generator.read_mat = read_cached
    # Check the cache replacement against the actual original scipy MAT loader
    # for genuine first/middle/last windows across every class and both splits.
    import scipy.io
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix='simwisense_loader_', dir=OUT / 'setup') as tmp:
        for letter in labels:
            p = Path(tmp) / f'{letter}_batch'
            p.mkdir()
            for split in ['Train', 'Test']:
                x = cache[(split, letter)]
                for index in [0, len(x) // 2, len(x) - 1]:
                    filename = f'{letter}_batch/batch_{index}.mat'
                    csi = x[index, ..., 0].astype(np.float64) + 1j * x[index, ..., 1].astype(np.float64)
                    scipy.io.savemat(Path(tmp) / filename, {'csi_mon': csi})
                    actual, label = original_read_mat(tmp, filename, 242)
                    np.testing.assert_array_equal(actual.astype(np.float32), x[index])
                    assert label == labels.index(letter)
                    (Path(tmp) / filename).unlink()
    generators = {}
    for split in ['train', 'val', 'test']:
        generators[split] = generator.DataGenerator(
            str(RUN / split), str(RUN / split / f'{split}_set.csv'), 242, 20,
            (50, 242, 2), batchsize=64, shuffle=(split != 'test'))
    config = dict(source_commit='b15c2548c22c7bbdf8fc78c60397c4d75aa9a237',
                  task='fine_grained, Classroom m1 -> Classroom m1', classes=20,
                  input_shape=[50, 242, 2], components=['real', 'imaginary'], epochs=15,
                  batch_size=64, adam_learning_rate=.01, checkpoint='minimum val_loss',
                  early_stopping=dict(min_delta=.05, patience=10),
                  reduce_lr=dict(patience=15, factor=.5, min_lr=.0001), seed=42,
                  split_note='Original recording intervals; fixed Bernoulli80/20 Train/Val. Authors did not fix RNG or os.walk order.',
                  boundary_note='Original length(csi)/814 interval formula; positive fractional indices rounded explicitly.',
                  data_cache='float32 real/imag equals original Keras float32 input; checked original MAT loader on120 real windows',
                  samples={k: len(v) for k, v in split_rows.items()},
                  evaluated_full_batches={k: len(generators[k]) * 64 for k in generators},
                  tensorflow=tf.__version__, paper_reference='Figure12 Classroom monitor M1; no claimed exact per-monitor numeric target',
                  source_files=files_meta)
    (RUN / 'config.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2), flush=True)
    model = baseline.get_baseline_model(50, 20, 242, fc1=256, fc2=128)
    model.compile(optimizer=tf.keras.optimizers.Adam(.01), loss='categorical_crossentropy', metrics=['accuracy'])
    checkpoint = RUN / 'best_model.h5'
    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            metrics = {k: float(v) for k, v in (logs or {}).items()}
            with (RUN / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(dict(epoch=epoch + 1, **metrics)) + '\n')
            save_status('training', completed_epochs=epoch + 1, total_epochs=15, metrics=metrics)
    original_fit = model.fit
    def logged_fit(*args, **kwargs):
        kwargs['callbacks'] = list(kwargs.get('callbacks', [])) + [Progress()]
        kwargs.update(workers=1, use_multiprocessing=False, max_queue_size=2)
        return original_fit(*args, **kwargs)
    model.fit = logged_fit
    save_status('training', completed_epochs=0, total_epochs=15)
    history = baseline.train_model(model, generators['train'], generators['val'], str(checkpoint))
    serializable_history = {key: [float(value) for value in values]
                            for key, values in history.history.items()}
    (RUN / 'history.json').write_text(json.dumps(serializable_history, indent=2))
    del model
    tf.keras.backend.clear_session()
    best = tf.keras.models.load_model(checkpoint)
    loss, accuracy = best.evaluate(generators['test'], verbose=1, workers=1, use_multiprocessing=False)
    probabilities = best.predict(generators['test'], verbose=1, workers=1, use_multiprocessing=False)
    predictions = np.argmax(probabilities, axis=1)
    indices = generators['test'].indexes[:len(predictions)]
    truth = np.array([labels.index(generators['test'].labels.iloc[i]) for i in indices])
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
    if not np.isclose(accuracy_score(truth, predictions), accuracy):
        raise RuntimeError('Prediction and evaluation accuracy disagree')
    np.savez_compressed(RUN / 'test_predictions.npz', y_true=truth, y_pred=predictions, probabilities=probabilities)
    for name, normalize in [('counts', None), ('normalized', 'true')]:
        pd.DataFrame(confusion_matrix(truth, predictions, labels=np.arange(20), normalize=normalize),
                     index=labels, columns=labels).to_csv(RUN / f'test_confusion_{name}.csv')
    result = dict(test_loss=float(loss), test_accuracy=float(accuracy),
                  test_macro_f1=float(f1_score(truth, predictions, average='macro')),
                  test_weighted_f1=float(f1_score(truth, predictions, average='weighted')),
                  tested_samples=len(truth), total_test_samples=len(split_rows['test']),
                  completed_epochs=len(history.history['loss']),
                  classification_report=classification_report(truth, predictions, labels=np.arange(20),
                                                            target_names=labels, output_dict=True, zero_division=0))
    (RUN / 'results.json').write_text(json.dumps(result, indent=2))
    save_status('completed', **{k: v for k, v in result.items() if k != 'classification_report'})
    print('RESULT', json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        RUN.mkdir(parents=True, exist_ok=True)
        save_status('failed', error=repr(exc))
        traceback.print_exc()
        sys.exit(1)
