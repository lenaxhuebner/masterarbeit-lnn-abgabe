"""Translate the published MATLAB extraction/split into NumPy without resampling."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/deepseg'
OUT = ROOT / 'data/processed/deepseg/original_split'


def save_mat(name, data):
    # Store the same HDF5 axis order read by the original mat2Npy loader.
    axes = (0, 3, 2, 1) if data.ndim == 4 else None
    stored = data.transpose(axes) if axes else data[None, :]
    with h5py.File(OUT / (name + '.mat'), 'w') as f:
        f.create_dataset(name, data=stored)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    buckets = {task: {split: [] for split in ['base', 'train', 'test']}
               for task in ['action', 'segment']}
    labels = {task: {split: [] for split in ['base', 'train', 'test']}
              for task in buckets}
    for user in range(1, 6):
        files = sorted((DATA / 'amplitudes' / f'user{user}').glob('*.mat'))
        if len(files) != 30:
            raise ValueError(f'user{user}: expected 30 complete amplitude files, got {len(files)}')
        with (DATA / 'labels' / f'user{user}ManualSegment.csv').open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 300:
            raise ValueError('Expected 300 labels per person')
        for i, path in enumerate(files):
            with h5py.File(path) as f:
                amplitude = np.asarray(f['data_']).transpose(2, 1, 0)
            difference = np.diff(amplitude, axis=0)
            events = rows[10 * i:10 * (i + 1)]
            repeat = int(path.stem.rsplit('_', 1)[1])
            split = 'base' if repeat <= 2 else 'train' if repeat <= 5 else 'test'
            action, state, categories, state_categories = [], [], [], []
            for event in events:
                if '55' + event['fileName'] != path.stem:
                    raise ValueError('CSV order differs from MATLAB sorted file order')
                start, end = int(event['startPoint']), int(event['endPoint'])
                middle = (start + end) // 2
                window = amplitude[middle - 100:middle + 100]
                if window.shape != (200, 30, 3):
                    raise ValueError('Classification window outside file')
                action.append(window)
                categories.append(int(event['ativityCategory']))
                static_start, static_end = end + 61, end + 180
                if static_end > len(amplitude):
                    static_start, static_end = start - 179, start - 60
                # MATLAB stores start, motion, static, end in this order.
                bounds = [(start - 59, start + 60, 2),
                          (middle - 59, middle + 60, 3),
                          (static_start, static_end, 1),
                          (end - 59, end + 60, 4)]
                for lo, hi, category in bounds:
                    window = difference[lo - 1:hi]
                    if lo < 1 or window.shape != (120, 30, 3):
                        raise ValueError(f'State window outside file: {path.name}, {lo}, {hi}')
                    state.append(window)
                    state_categories.append(category)
                records.append({'person': user, 'recording': path.stem,
                                'activity_number': int(event['activityNumber']),
                                'class': categories[-1], 'start': start, 'end': end,
                                'split': 'test' if split == 'test' else 'train',
                                'combine_group': split})
            for task, xs, ys in [('action', action, categories),
                                 ('segment', state, state_categories)]:
                buckets[task][split].append(np.stack(xs))
                labels[task][split].extend(ys)
            print('EXTRACTED', path.name, split, flush=True)
    report = {'recordings': 150, 'activities': len(records), 'tasks': {}}
    for task in buckets:
        for split, groups in [('BaseTrain', ['base', 'train']), ('Test', ['test'])]:
            xs = np.concatenate([x for group in groups for x in buckets[task][group]])
            ys = np.array([y for group in groups for y in labels[task][group]], dtype=np.float64)
            save_mat(task + split + 'Csi', xs)
            save_mat(task + split + 'Lab', ys)
            # Check the original loader's exact transpose recovers our array.
            with h5py.File(OUT / (task + split + 'Csi.mat')) as f:
                recovered = np.asarray(f[task + split + 'Csi']).transpose(0, 3, 2, 1)
                np.testing.assert_array_equal(recovered, xs)
            report['tasks'][task + split] = {
                'shape': list(xs.shape), 'classes': np.unique(ys, return_counts=True)[1].tolist(),
                'minimum': float(xs.min()), 'maximum': float(xs.max())}
    (OUT / 'examples.json').write_text(json.dumps(records, indent=2))
    (OUT / 'extraction_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
