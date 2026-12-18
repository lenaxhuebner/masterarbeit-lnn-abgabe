"""Stream pinned public CSVs; retain statistics only, not multi-GB raw data.

Run with a Python environment containing numpy. Does not import author code.
"""
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
INFO = json.loads((ROOT / 'home_hf_info.json').read_text())
REV = INFO['sha']
META = json.loads((ROOT / 'home_dataset_metadata.json').read_text())
URL = f'https://huggingface.co/datasets/gadgadgad/HomeHAR/resolve/{REV}/'


def audit(name):
    digest = hashlib.sha256()
    counts = collections.Counter()
    times, all_times, seq = [], [], []
    bad_examples = []
    field_counts = collections.Counter()
    csi_min, csi_max = 100000, -100000
    byte_count = 0
    first_payloads = hashlib.sha256()
    with urllib.request.urlopen(URL + name, timeout=120) as response:
        header = response.readline()
        digest.update(header)
        byte_count += len(header)
        columns = next(csv.reader([header.decode('utf-8-sig')]))
        for line_number, raw in enumerate(response, 2):
            digest.update(raw)
            byte_count += len(raw)
            counts['physical_rows'] += 1
            try:
                row = next(csv.reader([raw.decode('utf-8')], strict=True))
                field_counts[len(row)] += 1
                if len(row) != len(columns):
                    raise ValueError(f'field_count={len(row)}')
                if row[0] != 'CSI_DATA':
                    counts['non_csi_rows'] += 1
                    continue
                t = int(row[9])
                all_times.append(t)
                values = json.loads(row[14])
                if len(values) != 128 or not all(isinstance(x, int) for x in values):
                    raise ValueError(f'CSI_components={len(values)}')
                counts['valid_csi_rows'] += 1
                times.append(t)
                seq.append(int(row[1]))
                csi_min = min(csi_min, min(values))
                csi_max = max(csi_max, max(values))
                counts['all_zero_csi_rows'] += not any(values)
                counts['first_word_flag_nonzero'] += int(row[13]) != 0
                counts['rx_state_nonzero'] += int(row[11]) != 0
                if counts['valid_csi_rows'] <= 1000:
                    first_payloads.update(json.dumps(values, separators=(',', ':')).encode())
            except Exception as exc:
                counts['invalid_rows'] += 1
                if len(bad_examples) < 5:
                    bad_examples.append({'line': line_number, 'error': str(exc),
                                         'prefix': raw[:140].decode(errors='replace')})
    t = np.asarray(times, dtype=np.int64)
    dt = np.diff(t)
    positive = dt[dt > 0]
    original_ts = np.asarray(all_times[:len(t)], dtype=np.int64)
    mismatch = int(np.count_nonzero(original_ts != t)) if len(original_ts) == len(t) else None
    duration = float((t[-1] - t[0]) / 1e6) if len(t) > 1 else 0
    # Number of model windows for the exact official bin-count/stride rules.
    # This is not execution of its CSV parser or full feature extraction.
    n_resampled = int(np.ceil(duration * 150))
    windows = {str(w): max(0, (n_resampled - w) // w + 1) for w in (500, 1000, 2000)}
    result = {'file': name, 'revision': REV, 'bytes': byte_count,
              'sha256': digest.hexdigest(), 'counts': dict(counts),
              'field_counts': dict(field_counts), 'bad_examples': bad_examples,
              'csi_integer_range': [csi_min, csi_max],
              'first_1000_payloads_sha256': first_payloads.hexdigest(),
              'start_timestamp_us': int(t[0]), 'end_timestamp_us': int(t[-1]),
              'duration_seconds': duration, 'observed_packet_rate_hz': len(t) / duration,
              'seq_equals_local_timestamp': bool(np.array_equal(seq, t)),
              'dt_zero': int((dt == 0).sum()), 'dt_negative': int((dt < 0).sum()),
              'positive_dt_us': {str(q): float(np.percentile(positive, q))
                                 for q in (0, 1, 50, 95, 99, 100)},
              'gaps_gt_10ms': int((dt > 10000).sum()),
              'gaps_gt_100ms': int((dt > 100000).sum()),
              'gaps_gt_1s': int((dt > 1000000).sum()),
              'official_timestamp_index_mismatches_line_parser': mismatch,
              'official_resampled_count_estimate': n_resampled,
              'official_nonoverlap_windows_estimate': windows}
    out = ROOT / 'full_audit' / (name.replace('/', '__') + '.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"DONE {name}: {len(t)} valid, {counts['invalid_rows']} invalid, "
          f"{duration:.2f}s, dt<0={result['dt_negative']}", flush=True)
    return result


def main():
    names = [x['rfilename'] for x in INFO['siblings'] if x['rfilename'].endswith('.csv')]
    tree = json.load(urllib.request.urlopen(
        f'https://huggingface.co/api/datasets/gadgadgad/HomeHAR/tree/{REV}?recursive=true'))
    (ROOT / 'home_hf_tree.json').write_text(json.dumps(tree, indent=2))
    expected = {x['path']: x.get('lfs', {}).get('oid') for x in tree}
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(audit, name): name for name in names}
        for task in concurrent.futures.as_completed(tasks):
            try:
                r = task.result()
                r['lfs_sha256_matches'] = r['sha256'] == expected.get(r['file'])
                results.append(r)
            except Exception as exc:
                error = {'file': tasks[task], 'error': str(exc)}
                errors.append(error)
                print('ERROR', error, flush=True)
    out = {'revision': REV, 'files': sorted(results, key=lambda x: x['file']),
           'errors': errors,
           'metadata_paths_missing': [e['path'] for e in META['files'] if e['path'] not in names],
           'note': 'Strict physical-line CSV audit, not an exact emulation of pandas skip logic. '
                   'Time unit from author documentation. No training performed.'}
    (ROOT / 'full_audit.json').write_text(json.dumps(out, indent=2))
    print('COMPLETE', len(results), 'files;', len(errors), 'errors', flush=True)


if __name__ == '__main__':
    main()
