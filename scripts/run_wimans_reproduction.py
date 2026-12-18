#!/usr/bin/env python3
"""Run the unmodified official WiMANS LSTM; record provenance and best weights."""
import argparse
import builtins
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/wimans'
UPSTREAM = DATA / 'upstream'
OUT = ROOT / 'results/wimans/reproduction'
COMMIT = 'c36f94f20a5834fed22c6c208bb893ae4ae3f4e4'


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Synthetic one-epoch GPU check, no benchmark result')
    parser.add_argument('--model', choices=['LSTM', 'CfC'], default='LSTM')
    args = parser.parse_args()
    reference = ROOT / 'results/wimans/reproduction'
    if args.model == 'CfC':
        OUT = ROOT / 'results/wimans/cfc_comparison'
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(UPSTREAM / 'benchmark/wifi_csi'))
    import torch
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    from preset import preset
    lstm = importlib.import_module('model.lstm')
    original_compile = torch.compile
    if args.model == 'CfC':
        # Load the adapter independently of src.models.__init__: the original
        # Python 3.9 environment cannot import all modern project classifiers.
        spec = importlib.util.spec_from_file_location('wimans_cfc', ROOT / 'src/models/wimans_cfc.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        lstm.LSTMM = adapter.WiMANSCfC

        def compile_recurrent_cell(model, *values, **kwargs):
            if isinstance(model, adapter.WiMANSCfC):
                # Avoid compiling a graph unrolled over 300 steps. Compile the
                # shared cell; recurrence, gradients and numerical math stay intact.
                model.layer_cfc = original_compile(model.layer_cfc)
                return model
            return original_compile(model, *values, **kwargs)

        torch.compile = compile_recurrent_cell

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this reproduction; GPU unavailable')
    preset['data']['wifi_band'] = ['5']
    preset['model'] = args.model
    preset['path']['data_x'] = str(DATA / 'amp')
    preset['path']['data_y'] = str(UPSTREAM / 'dataset/annotation.csv')
    preset['path']['save'] = str(OUT / 'result.json')
    metadata = {
        'started_utc': datetime.now(timezone.utc).isoformat(), 'upstream_commit': COMMIT,
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'seeds': list(range(39, 49)),
        'gpu': torch.cuda.get_device_name(), 'preset': preset, 'repeat': 10,
        'selection': 'Best test accuracy over 200 epochs, as in upstream (test used for selection)',
        'changes': ['Only paths and WiFi band overridden in memory',
                    'Progress logging and saving returned best weights added externally'],
        'software_limit': 'Core versions match; pip CUDA wheel and transitive packages differ from full Anaconda export',
        'source_sha256': {str(p.relative_to(UPSTREAM)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(UPSTREAM.rglob('*')) if p.is_file() and p.suffix in ('.py', '.yaml')},
    }
    if args.model == 'CfC':
        from importlib.metadata import version
        metadata['ncps'] = version('ncps')
        metadata['model'] = {
            'class': 'WiMANSCfC', 'hidden_size': 512, 'mode': 'default',
            'backbone_units': 128, 'backbone_layers': 1, 'activation': 'lecun_tanh',
            'delta_t': 1.0, 'time_unit': 'pooled index step (not measured seconds)',
            'compile': 'CfCCell only; eager temporal loop',
            'sha256': hashlib.sha256((ROOT / 'src/models/wimans_cfc.py').read_bytes()).hexdigest(),
        }
        metadata['changes'].append('Replace only LSTM by CfCCell; constant normalized dt=1')
        metadata['parameters'] = sum(p.numel() for p in lstm.LSTMM((3000, 270), (54,)).parameters())
    if args.smoke:
        # Match the real train and full-test batch sizes. This measures feasibility,
        # not predictive performance; synthetic data are never mixed with the dataset.
        torch.random.manual_seed(39)
        from torch.utils.data import TensorDataset
        model = torch.compile(lstm.LSTMM((3000, 270), (54,)).cuda())
        train_set = TensorDataset(torch.rand(128, 3000, 270), torch.zeros(128, 6, 9, dtype=torch.int64))
        test_set = TensorDataset(torch.rand(377, 3000, 270), torch.zeros(377, 6, 9, dtype=torch.int64))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
        loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6] * 54).cuda())
        lstm.train(model, optimizer, loss, train_set, test_set, .5, 128, 1, torch.device('cuda'))
        metadata['peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
        metadata['purpose'] = 'Synthetic feasibility check only, not a reproduction result'
        write_json(OUT / 'smoke.json', metadata)
        print('Synthetic GPU check passed.', flush=True)
        return

    if (OUT / 'result.json').exists():
        raise FileExistsError('result.json exists; refusing to overwrite a completed run')
    manifest = json.loads((reference / 'dataset_manifest.json').read_text())
    if len(manifest['files']) != 1881:
        raise RuntimeError('Incomplete dataset manifest')
    from load_data import load_data_y
    from sklearn.model_selection import train_test_split
    labels = load_data_y(preset['path']['data_y'], ['classroom'], ['5'], preset['data']['num_users'])['label'].tolist()
    if labels != [r['label'] for r in manifest['files']]:
        raise RuntimeError('Manifest and official loader order disagree')
    train_labels, test_labels = train_test_split(labels, test_size=.2, shuffle=True, random_state=39)
    if args.model == 'CfC':
        reference_split = json.loads((reference / 'split.json').read_text())
        if train_labels != reference_split['train'] or test_labels != reference_split['test']:
            raise RuntimeError('Split differs from completed LSTM reference')
    write_json(OUT / 'split.json', {'random_state': 39, 'train': train_labels, 'test': test_labels})
    write_json(OUT / 'metadata.json', metadata)
    (OUT / 'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))

    status = {'state': 'loading', 'repeat': None, 'epoch': None, 'completed_repeats': 0}
    original_print = builtins.print
    epoch_log = (OUT / 'epochs.log').open('w', buffering=1)
    original_train = lstm.train

    def observed_print(*values, **kwargs):
        original_print(*values, **kwargs)
        if values and values[0] == 'Repeat':
            status.update(state='training', repeat=int(values[1]), epoch=None)
            write_json(OUT / 'status.json', status)
        elif values and isinstance(values[0], str) and re.match(r'^Epoch \d+/', values[0]):
            line = ' '.join(str(v) for v in values)
            epoch_log.write(f"repeat={status['repeat']} {line}\n")
            status.update(epoch=int(values[0].split()[1].split('/')[0]), last_epoch=line,
                          updated_utc=datetime.now(timezone.utc).isoformat())
            write_json(OUT / 'status.json', status)

    def observed_train(*values, **kwargs):
        weights = original_train(*values, **kwargs)
        if weights is None:
            raise RuntimeError('Official trainer returned no best weights')
        checkpoint = OUT / f"best_repeat_{status['repeat']}.pt"
        torch.save({key: value.detach().cpu() for key, value in weights.items()}, checkpoint)
        status['completed_repeats'] += 1
        write_json(OUT / 'status.json', status)
        return weights

    builtins.print = observed_print
    lstm.train = observed_train
    try:
        sys.argv = ['run.py', '--model=LSTM', '--task=activity', '--repeat=10']
        importlib.import_module('run').run()
        result = json.loads((OUT / 'result.json').read_text())
        if args.model == 'CfC':
            result['model'] = 'CfC'
            write_json(OUT / 'result.json', result)
        summary = {'paper_accuracy_percent': 60.6, 'paper_std_percentage_points': .28,
                   'observed_accuracy_percent': 100 * result['accuracy']['avg'],
                   'observed_std_percentage_points': 100 * result['accuracy']['std'],
                   'difference_percentage_points': 100 * result['accuracy']['avg'] - 60.6,
                   'note': 'Same experiment protocol; numerical equality is not guaranteed across hardware/builds.'}
        write_json(OUT / 'comparison.json', summary)
        if args.model == 'CfC':
            baseline = json.loads((reference / 'result.json').read_text())
            write_json(OUT / 'comparison.json', {
                'lstm_accuracy_percent': 100 * baseline['accuracy']['avg'],
                'lstm_std_percentage_points': 100 * baseline['accuracy']['std'],
                'cfc_accuracy_percent': 100 * result['accuracy']['avg'],
                'cfc_std_percentage_points': 100 * result['accuracy']['std'],
                'cfc_minus_lstm_percentage_points': 100 * (result['accuracy']['avg'] - baseline['accuracy']['avg']),
                'protocol': 'Same data/split/seeds/optimizer/epochs/test-based selection; recurrent module replaced',
            })
        status.update(state='complete', result=str(OUT / 'result.json'))
    except BaseException:
        status.update(state='failed', error=traceback.format_exc())
        raise
    finally:
        builtins.print = original_print
        torch.compile = original_compile
        epoch_log.close()
        write_json(OUT / 'status.json', status)


if __name__ == '__main__':
    main()
