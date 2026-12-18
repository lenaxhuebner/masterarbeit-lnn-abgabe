"""Follow up files whose syntactically valid rows have backwards time jumps."""
import concurrent.futures
import csv
import json
from pathlib import Path
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parent
FULL = json.loads((ROOT / 'full_audit.json').read_text())


def check(entry):
    url = ('https://huggingface.co/datasets/gadgadgad/HomeHAR/resolve/'
           + FULL['revision'] + '/' + entry['file'])
    times, bad, examples = [], 0, []
    with urllib.request.urlopen(url, timeout=120) as response:
        next(response)
        for n, raw in enumerate(response, 2):
            try:
                r = next(csv.reader([raw.decode()], strict=True))
                if len(r) != 15 or r[0] != 'CSI_DATA':
                    continue
                v = json.loads(r[14])
                if len(v) != 128 or not all(isinstance(x, int) for x in v):
                    continue
                t = int(r[9])
                # Conservative header consistency, not a proof of firmware timing.
                problems = []
                if not 0 <= t < 2**32:
                    problems.append('timestamp outside uint32')
                if int(r[12]) != 128:
                    problems.append('declared CSI length != 128')
                if not -128 <= int(r[3]) <= 0:
                    problems.append('RSSI outside plausible signed-byte range')
                if not 1 <= int(r[8]) <= 14:
                    problems.append('channel outside 2.4GHz range')
                if problems:
                    bad += 1
                    if len(examples) < 5:
                        examples.append({'physical_line': n, 'problems': problems,
                                         'header': r[:14]})
                else:
                    times.append(t)
            except Exception:
                continue
    dt = np.diff(np.asarray(times, dtype=np.int64))
    result = {'file': entry['file'], 'header_rejected_rows': bad,
              'header_examples': examples, 'remaining_rows': len(times),
              'remaining_negative_dt': int((dt < 0).sum()),
              'remaining_zero_dt': int((dt == 0).sum()),
              'remaining_dt_us': {str(q): float(np.percentile(dt, q))
                                  for q in (0, 50, 95, 99, 100)}}
    (ROOT / 'full_audit' / (entry['file'].replace('/', '__') + '.headers.json')).write_text(
        json.dumps(result, indent=2))
    print(entry['file'], 'header rejected', bad, 'remaining negative', result['remaining_negative_dt'], flush=True)
    return result


if __name__ == '__main__':
    entries = [e for e in FULL['files'] if e['dt_negative']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, entries))
    (ROOT / 'time_header_followup.json').write_text(json.dumps(results, indent=2))
