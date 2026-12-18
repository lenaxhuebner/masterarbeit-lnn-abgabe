#!/usr/bin/env python3
"""Fetch the official classroom/5 GHz amplitude subset; resumable, no interpolation."""
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/wimans'
OUT = ROOT / 'results/wimans/reproduction'


def fetch(row):
    label = row['label']
    target = DATA / 'amp' / f'{label}.npy'
    for attempt in range(12):
        try:
            if not target.exists():
                query = urllib.parse.urlencode({'file_name': f'wifi_csi/amp/{label}.npy'})
                url = 'https://www.kaggle.com/api/v1/datasets/download/shuokanghuang/wimans?' + query
                with urllib.request.urlopen(url, timeout=120) as response:
                    content = response.read()
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    content = archive.read(f'{label}.npy')
                temp = target.with_suffix('.part')
                temp.write_bytes(content)
                temp.replace(target)
            array = np.load(target, mmap_mode='r', allow_pickle=False)
            if array.dtype != np.float32 or array.ndim != 4 or array.shape[1:] != (3, 3, 30) or not 0 < len(array) <= 3000:
                raise ValueError(f'Unexpected array: {label} {array.shape} {array.dtype}')
            return {'label': label, 'shape': list(array.shape), 'dtype': str(array.dtype),
                    'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'bytes': target.stat().st_size}
        except Exception as exc:
            if attempt == 11:
                raise RuntimeError(f'{label}: {exc}') from exc
            print(f'Retry {label} ({attempt + 1}): {exc}', flush=True)
            time.sleep(min(2 ** attempt, 30))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA / 'amp').mkdir(parents=True, exist_ok=True)
    annotation = DATA / 'upstream/dataset/annotation.csv'
    with annotation.open(encoding='utf-8-sig') as handle:
        rows = [r for r in csv.DictReader(handle) if r['environment'] == 'classroom' and r['wifi_band'] == '5'
                and r['number_of_users'] in ('0', '1', '2', '3', '4', '5')]
    records = {}
    print(f'Downloading/verifying {len(rows)} original amplitude arrays', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, row) for row in rows]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records[record['label']] = record
            if len(records) % 25 == 0 or len(records) == len(rows):
                print(f'Completed {len(records)}/{len(rows)}', flush=True)
                (OUT / 'download_progress.json').write_text(json.dumps({'completed': len(records), 'total': len(rows)}))
    manifest = {'source': 'https://www.kaggle.com/datasets/shuokanghuang/wimans',
                'annotation_sha256': hashlib.sha256(annotation.read_bytes()).hexdigest(),
                'environment': 'classroom', 'wifi_band': '5',
                'files': [records[row['label']] for row in rows]}
    (OUT / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Download complete; every array checked and hashed.', flush=True)


if __name__ == '__main__':
    main()
