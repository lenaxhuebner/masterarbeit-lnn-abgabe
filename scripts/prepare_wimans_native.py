#!/usr/bin/env python3
"""Retain raw MATs temporarily; audit every packet against the official export."""
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/wimans'
OUT = ROOT / 'results/wimans/native_lstm_pilot'
CACHE = Path('/tmp/wimans-native-raw')
TIMES = ROOT / 'data/processed/wimans/native_times'


def packet_times(timestamp_low):
    raw = np.asarray(timestamp_low, dtype=np.int64) % (2 ** 32)
    differences = np.diff(raw)
    differences[differences < -(2 ** 31)] += 2 ** 32
    if np.any(differences < 0):
        raise ValueError('Non-wrap backward packet timestamp')
    relative = np.concatenate(([0], np.cumsum(differences))).astype(np.float64) * 1e-6
    return raw.astype(np.uint32), relative


def prepare(record):
    label = record['label']
    target = CACHE / f'{label}.mat'
    audit = TIMES / f'{label}.json'
    if audit.exists() and target.exists() and (TIMES / f'{label}.npz').exists():
        saved = json.loads(audit.read_text())
        if hashlib.sha256(target.read_bytes()).hexdigest() == saved['raw_sha256']:
            return saved
    for attempt in range(12):
        try:
            if not target.exists():
                probe = DATA / 'raw_probes' / target.name
                if probe.exists():
                    shutil.copyfile(probe, target)
                else:
                    query = urllib.parse.urlencode({'file_name': f'wifi_csi/mat/{label}.mat'})
                    url = 'https://www.kaggle.com/api/v1/datasets/download/shuokanghuang/wimans?' + query
                    with urllib.request.urlopen(url, timeout=120) as response:
                        content = response.read()
                    with zipfile.ZipFile(io.BytesIO(content)) as archive:
                        content = archive.read(f'{label}.mat')
                    temp = target.with_suffix('.part')
                    temp.write_bytes(content)
                    temp.replace(target)
            break
        except Exception as exc:
            if attempt == 11:
                raise
            print(f'Retry {label}: {exc}', flush=True)
            time.sleep(min(2 ** attempt, 30))
    trace = loadmat(target, simplify_cells=True)['trace']
    amplitude = np.stack([np.abs(packet['csi']) for packet in trace]).astype(np.float32)
    export_path = DATA / 'amp' / f'{label}.npy'
    export = np.load(export_path, allow_pickle=False)
    if hashlib.sha256(export_path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Official amplitude changed: {label}')
    if not np.array_equal(amplitude, export):
        raise ValueError(f'Raw/export mismatch: {label}')
    low, seconds = packet_times([packet['timestamp_low'] for packet in trace])
    np.savez_compressed(TIMES / f'{label}.npz', timestamp_low=low, time_seconds=seconds,
                        delta_seconds=np.diff(seconds, prepend=0))
    result = {'label': label, 'packets': len(trace), 'raw_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
              'amplitude_sha256': record['sha256'], 'raw_export_exact_match': True,
              'duration_seconds': float(seconds[-1]), 'zero_intervals': int(np.count_nonzero(np.diff(seconds) == 0)),
              'raw_path': str(target), 'timestamps_path': str(TIMES / f'{label}.npz')}
    audit.write_text(json.dumps(result, indent=2))
    return result


def main():
    for path in (OUT, CACHE, TIMES):
        path.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'results/wimans/reproduction/dataset_manifest.json').read_text())
    records = manifest['files']
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(prepare, record) for record in records]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            results[record['label']] = record
            if len(results) % 25 == 0 or len(results) == len(records):
                progress = {'completed': len(results), 'total': len(records)}
                (OUT / 'raw_progress.json').write_text(json.dumps(progress))
                print(progress, flush=True)
    (OUT / 'raw_manifest.json').write_text(json.dumps({
        'source': manifest['source'], 'cache_warning': 'Raw MAT cache in /tmp is temporary; timestamps/audits persist',
        'timestamp_unit': 'Intel timestamp_low microseconds, uint32 wrap corrected',
        'files': [results[record['label']] for record in records]}, indent=2))
    print('All raw packet sequences exactly match amplitude exports; timestamps saved.', flush=True)


if __name__ == '__main__':
    main()
