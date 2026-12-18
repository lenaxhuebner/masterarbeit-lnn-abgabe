"""Download the public DeepSeg amplitudes/labels with resumable per-file cache.

No credentials required. Only the normal public Drive confirmation form is
followed. Existing files are checked for HDF5/CSV signatures before reuse.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/dataset_search/after_wimans/model_independent/DeepSeg'


class DriveHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = {}
        self.action = ''
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get('data-id') and a.get('data-tooltip'):
            self.entries[a['data-id']] = a['data-tooltip']
        if tag == 'form':
            self.action = a.get('action', '')
        if tag == 'input' and a.get('type') == 'hidden':
            self.fields[a['name']] = a.get('value', '')


def listing(folder, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    url = 'https://drive.google.com/drive/folders/' + folder
    with urllib.request.urlopen(url, timeout=90) as r:
        body = r.read().decode()
    parser = DriveHTML()
    parser.feed(body)
    if not parser.entries:
        raise RuntimeError('No public entries in ' + url)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.with_suffix('.html').write_text(body)
    cache.write_text(json.dumps(parser.entries, indent=2))
    return parser.entries


def valid(path, kind):
    if not path.exists():
        return False
    with path.open('rb') as f:
        prefix = f.read(128)
    if kind == 'amplitudes':
        return prefix.startswith(b'MATLAB 7.3')
    if kind == 'labels':
        return prefix.startswith(b'fileNumber,activityNumber,')
    return path.stat().st_size > 100000 and not prefix.lstrip().startswith(b'<')


def download(file_id, path, kind):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not valid(path, kind):
        for attempt in range(4):
            try:
                url = 'https://drive.google.com/uc?' + urllib.parse.urlencode(
                    {'export': 'download', 'id': file_id})
                response = urllib.request.urlopen(url, timeout=120)
                if 'text/html' in response.headers.get('Content-Type', ''):
                    parser = DriveHTML()
                    parser.feed(response.read().decode())
                    response.close()
                    if parser.action != 'https://drive.usercontent.google.com/download':
                        raise RuntimeError('No public download confirmation for ' + path.name)
                    url = parser.action + '?' + urllib.parse.urlencode(parser.fields)
                    response = urllib.request.urlopen(url, timeout=120)
                tmp = path.with_suffix(path.suffix + '.part')
                with response, tmp.open('wb') as f:
                    shutil.copyfileobj(response, f)
                if not valid(tmp, kind):
                    raise RuntimeError('Invalid downloaded format: ' + path.name)
                tmp.replace(path)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'id': file_id, 'path': str(path.relative_to(ROOT)),
            'bytes': path.stat().st_size, 'sha256': digest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['amplitudes', 'raw'], default='amplitudes')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    target = ROOT / 'data/raw/deepseg'
    cache = SOURCE / 'download_listings'
    cache.mkdir(exist_ok=True)
    folder_id = ('1PLzV6ZWAauMQLf08NUkd5UeKrqyGMHgv' if args.kind == 'amplitudes'
                 else '1vUeJYChsDgBzv7bJbiKDEfAHQje3SW9G')
    folders = listing(folder_id, cache / (args.kind + '.json'))
    tasks = []
    for folder, description in sorted(folders.items(), key=lambda item: item[1]):
        user = description.split()[0]
        if args.kind == 'raw':
            user = user.split('_')[0]
        files = listing(folder, cache / (args.kind + '_' + user + '.json'))
        suffix = '.mat' if args.kind == 'amplitudes' else '.dat'
        for file_id, name in sorted(files.items(), key=lambda item: item[1]):
            name = name.removesuffix(' Binary')
            if name.endswith(suffix):
                tasks.append((file_id, target / args.kind / user / name, args.kind))
    labels = listing('1855zX-93QjmAt2wSeJk0rTJRiPaFMGBd', cache / 'labels.json')
    for file_id, name in labels.items():
        name = name.removesuffix(' CSV').removesuffix(' Binary')
        if '.csv' in name:
            name = name[:name.index('.csv') + 4]
            tasks.append((file_id, target / 'labels' / name, 'labels'))
    print('DOWNLOAD_TASKS', len(tasks), flush=True)
    manifest = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, *task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            entry = future.result()
            manifest.append(entry)
            (target / (args.kind + '_manifest.json')).write_text(
                json.dumps(sorted(manifest, key=lambda item: item['path']), indent=2))
            print('DONE', i, '/', len(tasks), entry['path'], entry['bytes'], flush=True)
    print('DOWNLOAD_COMPLETE', args.kind, len(manifest), flush=True)


if __name__ == '__main__':
    main()
