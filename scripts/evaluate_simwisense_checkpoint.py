"""Finish test evaluation from the best saved model without retraining."""
import hashlib
import json
import os
from pathlib import Path
import sys

from run_simwisense_reproduction import DATA, OUT, ROOT, RUN, SRC, save_status


def main():
    site = Path(sys.prefix) / 'lib/python3.11/site-packages'
    if os.environ.get('SIMWISENSE_EVAL_READY') != '1':
        os.environ.update(SIMWISENSE_EVAL_READY='1', TF_CPP_MIN_LOG_LEVEL='2',
            LD_LIBRARY_PATH=':'.join(str(p) for p in (site / 'nvidia').glob('*/lib')),
            XLA_FLAGS='--xla_gpu_cuda_data_dir=' + str(site / 'nvidia/cuda_nvcc'),
            NVIDIA_TF32_OVERRIDE='0', OMP_NUM_THREADS='4')
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve())])
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    save_status('evaluating_saved_checkpoint')
    config = json.loads((RUN / 'config.json').read_text())
    rows = [json.loads(line) for line in (RUN / 'metrics.jsonl').read_text().splitlines()]
    history = {key: [float(row[key]) for row in rows] for key in rows[0] if key != 'epoch'}
    (RUN / 'history.json').write_text(json.dumps(history, indent=2))
    labels = list('ABCDEFGHIJKLMNOPQRST')
    expected_hashes = {entry['file']: entry['sha256'] for entry in config['source_files']}
    cache = {}
    for letter in labels:
        path = DATA / f'{letter}_Test.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hashes[str(path.relative_to(ROOT))]
        with np.load(path) as f:
            cache[letter] = f['x']
    sys.path.insert(0, str(SRC))
    import dataGenerator
    def read_cached(directory, filename, subcarriers):
        letter = filename[0]
        index = int(Path(filename).stem.split('_')[-1])
        return cache[letter][index, :, :subcarriers], labels.index(letter)
    dataGenerator.read_mat = read_cached
    generator = dataGenerator.DataGenerator(str(RUN / 'test'), str(RUN / 'test/test_set.csv'),
        242, 20, (50, 242, 2), batchsize=64, shuffle=False)
    checkpoint = RUN / 'best_model.h5'
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = tf.keras.models.load_model(checkpoint)
    loss, accuracy = model.evaluate(generator, verbose=2, workers=1, use_multiprocessing=False)
    probabilities = model.predict(generator, verbose=2, workers=1, use_multiprocessing=False)
    predictions = np.argmax(probabilities, axis=1)
    indices = generator.indexes[:len(predictions)]
    truth = np.array([labels.index(generator.labels.iloc[i]) for i in indices])
    assert np.isclose(accuracy_score(truth, predictions), accuracy)
    assert len(truth) == config['evaluated_full_batches']['test']
    np.savez_compressed(RUN / 'test_predictions.npz', y_true=truth, y_pred=predictions, probabilities=probabilities)
    for name, normalize in [('counts', None), ('normalized', 'true')]:
        pd.DataFrame(confusion_matrix(truth, predictions, labels=np.arange(20), normalize=normalize),
                     index=labels, columns=labels).to_csv(RUN / f'test_confusion_{name}.csv')
    result = dict(test_loss=float(loss), test_accuracy=float(accuracy),
        test_macro_f1=float(f1_score(truth, predictions, average='macro')),
        test_weighted_f1=float(f1_score(truth, predictions, average='weighted')),
        tested_samples=len(truth), total_test_samples=config['samples']['test'],
        completed_epochs=len(rows), best_checkpoint_epoch=min(rows, key=lambda r: r['val_loss'])['epoch'],
        checkpoint_sha256=checkpoint_hash, evaluation_recovered_after_history_json_error=True,
        classification_report=classification_report(truth, predictions, labels=np.arange(20),
            target_names=labels, output_dict=True, zero_division=0))
    (RUN / 'results.json').write_text(json.dumps(result, indent=2))
    save_status('completed', **{k: v for k, v in result.items() if k != 'classification_report'})
    queue = OUT / 'queue_status.json'
    state = json.loads(queue.read_text())
    state.update(stage='completed', returncode=0, note='Test evaluation recovered from saved checkpoint; no retraining')
    queue.write_text(json.dumps(state, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'classification_report'}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_status('failed', error=repr(error))
        raise
