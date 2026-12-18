"""Selectively decode original SiMWiSense PCAPs from the public remote ZIP.

Only Classroom/m1/fine_grained is selected. Each PCAP is CRC-checked before
decoding. Window boundaries mirror csi2batches_SimWiSense_fine_grained.m.
Temporary raw captures are removed after extraction, except the first one.
"""
from datetime import datetime, timezone
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time
import urllib.request
import urllib.error
import urllib.parse
import zlib

import csiread
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simwisense'
SETUP = OUT / 'setup'
DATA = ROOT / 'data/processed/simwisense/Classroom/m1'
RAW = ROOT / 'data/raw/simwisense'
NONZERO = np.r_[6:128, 131:251]


def status(stage, **kwargs):
    data = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **kwargs)
    tmp = OUT / 'preparation_status.json.tmp'
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(OUT / 'preparation_status.json')


def request_range(url, start, length):
    # Header requests also need retries: previously only compressed payload
    # chunks retried, so a transient500 on a 30-byte ZIP header stopped the queue.
    for attempt in range(6):
        # Give retries distinct cache keys: some intermediaries return a cached
        # response for a different Range on the same Google Drive URL.
        parts = urllib.parse.urlsplit(url)
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        query.append(('range_block', f'{start}_{length}'))
        if attempt:
            query.append(('range_retry', f'{start}_{length}_{time.time_ns()}'))
        request_url = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
        req = urllib.request.Request(request_url, headers={
            'Range': f'bytes={start}-{start+length-1}', 'Cache-Control': 'no-cache'})
        try:
            response = urllib.request.urlopen(req, timeout=120)
            expected = f'bytes {start}-{start+length-1}/'
            if response.status != 206 or not response.headers.get('Content-Range', '').startswith(expected):
                observed = f"HTTP {response.status}, Content-Range {response.headers.get('Content-Range', '')}"
                response.close()
                raise RuntimeError(f'Server did not honor exact HTTP range: {observed}')
            return response
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in [408,429,500,502,503,504]:
                raise
            if attempt == 5:
                raise
            print('RETRY_RANGE', start, 'attempt', attempt+1,
                  'HTTP', getattr(error,'code','network'), flush=True)
            time.sleep(min(30,2**attempt))


def extract(url, entry, target):
    with request_range(url, entry['offset'], 30) as r:
        header = r.read()
    h = struct.unpack('<4s5H3L2H', header)
    if h[0] != b'PK\x03\x04' or h[3] != 8:
        raise RuntimeError('Unsupported local ZIP header')
    start = entry['offset'] + 30 + h[-2] + h[-1]
    temporary = target.with_suffix('.pcap.part')
    decoder = zlib.decompressobj(-15)
    crc, written, received = 0, 0, 0
    digest = hashlib.sha256()
    last = 0
    block_limit = 4 * 1024**2
    with temporary.open('wb') as f:
        while received < entry['compressed']:
            # Bounded range windows make recovery from network failures cheap.
            chunk_size = min(block_limit, entry['compressed'] - received)
            compressed = None
            for attempt in range(4):
                try:
                    with request_range(url, start + received, chunk_size) as r:
                        compressed = r.read(chunk_size + 1)
                    if len(compressed) != chunk_size:
                        raise RuntimeError('Truncated compressed range')
                    break
                except Exception:
                    compressed = None
                    if attempt == 3:
                        if block_limit > 1024**2:
                            block_limit = 1024**2
                            print('SMALLER_DOWNLOAD_BLOCKS', target.name, flush=True)
                            break
                        raise
                    time.sleep(2 ** attempt)
            if compressed is None:
                continue
            data = decoder.decompress(compressed)
            f.write(data)
            digest.update(data)
            crc = zlib.crc32(data, crc)
            written += len(data)
            received += len(compressed)
            if time.monotonic() - last > 10:
                status('downloading', recording=entry['name'], compressed_received=received,
                       compressed_total=entry['compressed'])
                print('DOWNLOAD', target.name, received, '/', entry['compressed'], flush=True)
                last = time.monotonic()
        final = decoder.flush()
        f.write(final)
        digest.update(final)
        crc = zlib.crc32(final, crc)
        written += len(final)
    if written != entry['size'] or crc != entry['crc'] or not decoder.eof:
        raise RuntimeError('ZIP CRC/size check failed')
    temporary.replace(target)
    return digest.hexdigest()


def validate_decoder(capture, reader):
    """Compare csiread with the actual unpack function shipped by the authors."""
    library = ctypes.CDLL(str(SETUP / 'original_unpack.so'))
    function = library.unpack_float_acphy
    function.argtypes = [ctypes.c_int] * 7 + [ctypes.c_void_p] * 2
    values = np.empty(512, dtype=np.int32)
    with capture.open('rb') as f:
        f.seek(24)
        for i in range(100):
            _, _, length, original = struct.unpack('<4I', f.read(16))
            payload = f.read(length)
            if original != 1084 or length != 1084:
                raise RuntimeError('Original MATLAB frame-size condition differs')
            words = np.frombuffer(payload[60:1084], dtype='<u4').copy()
            function(10, 1, 0, 1, 12, 6, 256, words.ctypes.data, values.ctypes.data)
            reference = values[0::2] + 1j * values[1::2]
            np.testing.assert_array_equal(reader.csi[i], reference)


def decode(capture, letter, entry, digest):
    status('decoding', recording=letter)
    reader = csiread.Nexmon(str(capture), chip='4366c0', bw=80, if_report=False)
    reader.read()
    if reader.count * 1100 + 24 != entry['size']:
        raise RuntimeError('Unexpected packet count/frame size; MATLAB equivalence needs review')
    if not np.all(reader.caplen == 1084) or not np.all(reader.wirelen == 1084):
        raise RuntimeError('Frames do not satisfy the original MATLAB condition')
    # Validate original C decoder on the first capture before using any data.
    if letter == 'A':
        validate_decoder(capture, reader)
    timestamps = reader.sec.astype(np.float64) + reader.usec.astype(np.float64) * (1e-9 if reader.nano else 1e-6)
    dt = np.diff(timestamps)
    reports = []
    # MATLAB colon starts with a fractional index; array indexing converts each
    # colon value to nearest integer (positive .5 rounds up). This needs explicit
    # treatment because its proportional packet boundaries are rarely integers.
    # The original expression is actually used as a numeric subscript, where
    # modern MATLAB rejects fractional values. Explicit rounding is recorded.
    for split, begin, end in [('Train', 5, 180), ('Test', 180, 240)]:
        a = reader.count / 814
        lo = int(np.floor(a * begin + .5))
        length = int(np.floor(a * (end - begin))) + 1
        hi = lo + length - 1
        images = length // 50
        starts = np.array([lo - 1 + (i - 1) * 50 for i in range(5, images - 5 + 1)])
        indices = starts[:, None] + np.arange(50)[None, :]
        csi = reader.csi[indices][:, :, NONZERO]
        x = np.empty((*csi.shape, 2), dtype=np.float32)
        x[..., 0] = csi.real
        x[..., 1] = csi.imag
        # Verify early storage cast equals the original Keras float32 input.
        np.testing.assert_array_equal(x[..., 0], csi.real.astype(np.float32))
        np.testing.assert_array_equal(x[..., 1], csi.imag.astype(np.float32))
        times = timestamps[indices]
        destination = DATA / f'{letter}_{split}.npz'
        np.savez_compressed(destination, x=x, timestamps=times, raw_packet_start=starts)
        reports.append(dict(split=split, samples=len(x), shape=list(x.shape),
                            first_packet=int(starts[0]), last_packet=int(indices[-1, -1]),
                            first_time=float(times[0, 0]), last_time=float(times[-1, -1]),
                            bytes=destination.stat().st_size))
        del csi, x, times, indices
        gc.collect()
    result = dict(recording=letter, archive_entry=entry['name'], raw_sha256=digest,
                  raw_bytes=entry['size'], compressed_bytes=entry['compressed'],
                  zip_crc_verified=True, packets=int(reader.count),
                  duration_s=float(timestamps[-1] - timestamps[0]),
                  median_dt_s=float(np.median(dt)), p99_dt_s=float(np.quantile(dt, .99)),
                  max_dt_s=float(dt.max()), nonpositive_dt=int(np.sum(dt <= 0)),
                  decoder_reference_first_100_packets='equal' if letter == 'A' else 'not repeated',
                  boundary_rule='round proportional boundaries; see original MATLAB fractional-index issue',
                  splits=reports)
    del reader
    gc.collect()
    return result


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    entries = json.loads((SETUP / 'zip_entries.json').read_text())
    selected = sorted([e for e in entries if e['name'].startswith(
        'Data/fine_grained/Classroom/80MHz/3mo/m1/CSI_pcap/') and e['name'].endswith('.pcap')],
        key=lambda e: e['name'])
    if len(selected) != 20:
        raise RuntimeError('Expected all twenty original activities')
    url = json.loads((SETUP / 'zip_access.json').read_text())['download_url']
    reports = []
    for entry in selected:
        letter = Path(entry['name']).stem
        report_path = DATA / f'{letter}_report.json'
        if report_path.exists() and all((DATA / f'{letter}_{s}.npz').exists() for s in ['Train', 'Test']):
            reports.append(json.loads(report_path.read_text()))
            continue
        if shutil.disk_usage(DATA).free < 3 * 1024**3:
            raise RuntimeError('Less than 3 GiB free; refusing to fill disk')
        capture = RAW / (letter + '.pcap')
        digest = extract(url, entry, capture)
        result = decode(capture, letter, entry, digest)
        report_path.write_text(json.dumps(result, indent=2))
        reports.append(result)
        if letter != 'A':
            capture.unlink()
        print('CLASS_COMPLETE', letter, [(r['split'], r['samples']) for r in result['splits']], flush=True)
        status('class_completed', recording=letter, completed_classes=len(reports), total_classes=20)
    (DATA / 'manifest.json').write_text(json.dumps(reports, indent=2))
    status('completed', completed_classes=20, data=str(DATA))
    print('PREPARATION_COMPLETE', DATA, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', error=repr(exc))
        raise
