"""Prepare a balanced, capped mixed-room/target-position temporal-block benchmark."""
import csv
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

import csiread
import numpy as np
import prepare_simwisense_reproduction as original

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/simwisense/mixed_blocks'
DATA = ROOT/'data/processed/simwisense/mixed_blocks'
RAW = ROOT/'data/raw/simwisense/mixed_temporary'
SPLITS = ['train', 'val', 'test']
COUNTS = [120, 40, 40]
ROUNDS = {'m1':(5,240), 'm2':(245,485), 'm3':(490,730)}
FIELDS = ['filename','label','source_file','window_index','room','monitor',
          'capture_group','raw_packet_start','time_start','time_end','nominal_start']


def selected_indices(starts, packet_count, monitor):
    """Choose complete original windows within separated 60/20/20 blocks.

    Coordinates use the authors' proportional packet axis (814 units/capture),
    NOT a claim of exact seconds. Two units are discarded on each block edge.
    """
    lo, hi = ROUNDS[monitor]
    edges = [lo, lo+.6*(hi-lo), lo+.8*(hi-lo), hi]
    a = packet_count/814
    begin = starts/a
    end = (starts+49)/a
    output = []
    for split, count, left, right in zip(SPLITS, COUNTS, edges, edges[1:]):
        valid = (begin >= left+2) & (end <= right-2)
        if monitor in ['m2','m3']:
            gap = (425,427) if monitor=='m2' else (670,672)
            valid &= (end < gap[0]) | (begin > gap[1])
        candidates = np.flatnonzero(valid)
        if len(candidates) < count:
            raise RuntimeError(f'Insufficient windows for {monitor}/{split}: {len(candidates)} < {count}')
        indices = candidates[np.linspace(0,len(candidates)-1,count,dtype=int)]
        assert len(np.unique(indices)) == count
        output.append(indices)
    merged = np.concatenate(output)
    assert len(np.unique(merged)) == sum(COUNTS)
    return output


def prepare_group(room, monitor, letter, entry, url):
    destination = DATA/f'{room}_{monitor}_{letter}.npz'
    report_path = destination.with_suffix('.json')
    if destination.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == report['sha256']
        return report
    original.status('preparing_group', room=room, monitor=monitor, activity=letter)
    packet_count = (entry['size']-24)//1100
    cached = ROOT/'data/processed/simwisense/Classroom/m1'
    capture = None
    if room=='Classroom' and monitor=='m1':
        # Reuse original values and native packet starts; no second download.
        arrays, timestamps, starts = [], [], []
        for part in ['Train','Test']:
            with np.load(cached/f'{letter}_{part}.npz') as f:
                arrays.append(f['x']); timestamps.append(f['timestamps']); starts.append(f['raw_packet_start'])
        available = np.concatenate(starts)
        selection = selected_indices(available,packet_count,monitor)
        indices = np.concatenate(selection)
        x = np.concatenate(arrays)[indices]
        times = np.concatenate(timestamps)[indices]
        starts = available[indices]
        source_report = json.loads((cached/f'{letter}_report.json').read_text())
        digest = source_report['raw_sha256']
        del arrays, timestamps
    else:
        if shutil.disk_usage(DATA).free < entry['size'] + 1536*1024**2:
            raise RuntimeError('Insufficient space for one transient capture plus 1.5 GiB reserve')
        capture = RAW/f'{room}_{monitor}_{letter}.pcap'
        # Only this script's temporary downloads may be removed.
        capture.with_suffix('.pcap.part').unlink(missing_ok=True)
        digest = original.extract(url,entry,capture)
        reader = csiread.Nexmon(str(capture),chip='4366c0',bw=80,if_report=False)
        reader.read()
        assert reader.count == packet_count
        assert np.all(reader.caplen==1084) and np.all(reader.wirelen==1084)
        if letter=='A':
            original.validate_decoder(capture,reader)
        all_times = reader.sec.astype(np.float64) + reader.usec.astype(np.float64)*(1e-9 if reader.nano else 1e-6)
        available = np.arange(0,packet_count-49,50,dtype=np.int64)
        selection = selected_indices(available,packet_count,monitor)
        starts = available[np.concatenate(selection)]
        indices = starts[:,None]+np.arange(50)[None,:]
        values = reader.csi[indices][:,:,original.NONZERO]
        x = np.stack([values.real,values.imag],axis=-1).astype(np.float32)
        times = all_times[indices]
        del values, reader, all_times
    assert x.shape==(sum(COUNTS),50,242,2) and np.isfinite(x).all()
    assert np.isfinite(times).all() and np.all(np.diff(times,axis=1)>=0)
    assert np.all(np.diff(starts)>=50)
    temp = destination.with_suffix('.tmp.npz')
    np.savez_compressed(temp,x=x,timestamps=times,raw_packet_start=starts)
    temp.replace(destination)
    rows, offset = {}, 0
    for split, count in zip(SPLITS,COUNTS):
        rows[split] = []
        for i in range(offset,offset+count):
            rows[split].append(dict(filename=f'{letter}_batch/batch_{i}.mat',label=ord(letter)-65,
                source_file=str(destination.relative_to(ROOT)),window_index=i,room=room,monitor=monitor,
                capture_group=f'{room}/{letter}',raw_packet_start=int(starts[i]),
                time_start=float(times[i,0]),time_end=float(times[i,-1]),
                nominal_start=float(starts[i]/packet_count*814)))
        offset += count
    report = dict(room=room,monitor=monitor,activity=letter,archive_entry=entry['name'],
        raw_sha256=digest,zip_crc_verified=True,packets=packet_count,
        file=str(destination.relative_to(ROOT)),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        rows=rows,decoder_check_first100='equal' if letter=='A' and capture else 'previously verified' if capture is None else 'not repeated')
    report_path.write_text(json.dumps(report,indent=2))
    if capture:
        capture.unlink()
    del x,times
    gc.collect()
    return report


def validate_rows(rows):
    # Check capture-aligned proportional coordinates across receiver files.
    for group in sorted({r['capture_group'] for part in rows.values() for r in part}):
        events = []
        for split, part in rows.items():
            for r in part:
                if r['capture_group']==group:
                    events.append((r['time_start'],r['time_end'],split))
        # Native PCAP times provide an additional conservative cross-receiver
        # check; fail rather than silently accept conflicting assignments.
        events.sort()
        last_end = {s:-float('inf') for s in SPLITS}
        for begin,end,split in events:
            assert all(begin-last_end[s] >= .1 for s in SPLITS if s!=split), (group,split,'cross-split overlap or <100ms guard')
            last_end[split] = max(last_end[split],end)
    for split, part in rows.items():
        assert len(part)==120*COUNTS[SPLITS.index(split)]
        for room in ['Classroom','Office']:
            for monitor in ROUNDS:
                for letter in 'ABCDEFGHIJKLMNOPQRST':
                    assert sum(r['room']==room and r['monitor']==monitor and r['label']==ord(letter)-65 for r in part)==COUNTS[SPLITS.index(split)]


def main():
    OUT.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True); RAW.mkdir(parents=True,exist_ok=True)
    original.OUT = OUT
    entries = json.loads((original.SETUP/'zip_entries.json').read_text())
    url = json.loads((original.SETUP/'zip_access.json').read_text())['download_url']
    reports = []; rows = {s:[] for s in SPLITS}
    for room in ['Classroom','Office']:
        for monitor in ROUNDS:
            for letter in 'ABCDEFGHIJKLMNOPQRST':
                name=f'Data/fine_grained/{room}/80MHz/3mo/{monitor}/CSI_pcap/{letter}.pcap'
                matches=[e for e in entries if e['name']==name]
                assert len(matches)==1
                report=prepare_group(room,monitor,letter,matches[0],url)
                reports.append(report)
                for s in SPLITS: rows[s].extend(report['rows'][s])
                original.status('group_completed',completed_groups=len(reports),total_groups=120)
                print('GROUP_COMPLETE',room,monitor,letter,len(reports),flush=True)
    validate_rows(rows)
    for split, part in rows.items():
        # Fixed order interleaves all conditions; counts are multiples of64.
        rng=np.random.default_rng(20261019+SPLITS.index(split)); rng.shuffle(part)
        directory=OUT/split;directory.mkdir(exist_ok=True)
        with (directory/f'{split}_set.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(part)
    config=dict(source_files=[dict(file=r['file'],sha256=r['sha256']) for r in reports],
        samples={s:len(p) for s,p in rows.items()},evaluated_full_batches={s:len(p) for s,p in rows.items()},
        split='60/20/20 chronological blocks per target round, 2 proportional units guard per edge',
        cap_per_room_monitor_activity=dict(zip(SPLITS,COUNTS)),split_seed=20261019,
        rooms=['Classroom','Office'],target_positions=list(ROUNDS),all_20_activities=True,
        validation='balanced, nonoverlapping packet windows, cross-split PCAP guard>=100ms within room/activity',
        limitation='Known rooms/target positions mixed, no unseen-person claim. Identity across rooms not independently verified. Temporal blocks from same long captures, not independent recordings. Proportional round labels follow author code.')
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    original.status('completed',groups=120,samples=config['samples'])


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);original.OUT=OUT
        original.status('failed',error=repr(error));traceback.print_exc();sys.exit(1)
