"""PDF-only GJWiFi E1 amplitude examples and native packet-interval histogram."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/gjwifi-description-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures/gjwifi/dataset_description'
OUT = ROOT / 'results/gjwifi/dataset_description'
MANIFEST = ROOT / 'data/manifests/gjwifi/paper_6class/losocv/environment_1/fold_test_subject_01.csv'
DATA = ROOT / 'data/processed/gjwifi/paper_amplitude_hampel'
NAMES = ['Keine Bewegung', 'Fallen', 'Gehen', 'Drehen', 'Hinsetzen/Aufstehen', 'Stift aufheben']


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'],
        'font.size': 12, 'axes.titlesize': 12, 'axes.labelsize': 12,
        'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
        'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False, 'pdf.fonttype': 42})
    rows = list(csv.DictReader(MANIFEST.open()))
    validation = [r for r in rows if r['split'] == 'validation' and r['timestamp_reconstructed'] == '0']
    excluded = sum(r['split'] == 'validation' and r['timestamp_reconstructed'] != '0' for r in rows)
    arrays = {}

    def array(name):
        if name not in arrays:
            arrays[name] = np.load(DATA / name, mmap_mode='r')
        return arrays[name]

    # Match recording_minmax in the existing model loader: bounds over all
    # manifest windows of that recording. No test recording is read here.
    bounds = {}
    for r in rows:
        key = (r['signals_relative_path'], r['recording_id'])
        a, b = int(r['frame_start']), int(r['frame_stop'])
        old = bounds.get(key, (a, b))
        bounds[key] = (min(a, old[0]), max(b, old[1]))
    subjects = sorted({int(r['subject']) for r in validation})
    subject = next(s for s in subjects if {int(r['label']) for r in validation if int(r['subject']) == s} == set(range(6)))
    channels = [0, 14, 29]  # Fixed before inspecting signals: antenna 1, SC 1/15/30.
    examples = []
    for label in range(6):
        pool = sorted([r for r in validation if int(r['subject']) == subject and int(r['label']) == label],
                      key=lambda r: r['window_id'])
        median = np.median([int(r['frame_stop'])-int(r['frame_start']) for r in pool])
        row = min(pool, key=lambda r: (abs(int(r['frame_stop'])-int(r['frame_start'])-median), r['window_id']))
        a, b = int(row['frame_start']), int(row['frame_stop'])
        start, stop = bounds[(row['signals_relative_path'], row['recording_id'])]
        signal = array(row['signals_relative_path'])
        whole = np.asarray(signal[start:stop], dtype=np.float32)
        lo = whole.min(0); span = whole.max(0)-lo
        span[span < 1e-6] = 1.
        x = (np.asarray(signal[a:b], dtype=np.float32)-lo)/span
        t = np.asarray(array(row['times_relative_path'])[a:b], dtype=float)
        t -= t[0]
        assert np.isfinite(x).all() and (np.diff(t) > 0).all()
        examples.append((row, x, t))
    fig, axes = plt.subplots(3, 2, figsize=(16/2.54, 16/2.54), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, right=.98, bottom=.12, top=.89, hspace=.43, wspace=.16)
    colors = ['#0072B2', '#D55E00', '#009E73']
    for ax, (row, x, t) in zip(axes.flat, examples):
        for c, color in zip(channels, colors):
            ax.plot(t, x[:, c], lw=.7, color=color, label=f'SC {c+1}')
        ax.set(title=NAMES[int(row['label'])], xlim=(0, 1), ylim=(-.025, 1.025))
        ax.set_xticks([0, .5, 1], ['0', '0,5', '1'])
        ax.grid(alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.54, .99), ncol=3, frameon=False, columnspacing=1.)
    fig.supxlabel('Zeit seit Fensterbeginn in s', y=.025, fontsize=12)
    fig.supylabel('Normierte Amplitude', x=.015, fontsize=12)
    fig.savefig(FIG / 'activity_amplitudes.pdf')
    plt.close(fig)

    # Overlapping windows must not count the same received packet edge twice.
    edges = {}
    for row in validation:
        key = row['times_relative_path']
        edges.setdefault(key, set()).update(range(int(row['frame_start']), int(row['frame_stop'])-1))
    intervals = []
    for name, indices in edges.items():
        i = np.array(sorted(indices), dtype=np.int64)
        times = array(name)
        intervals.append((np.asarray(times[i+1], dtype=float)-np.asarray(times[i], dtype=float))*1000)
    dt = np.concatenate(intervals)
    assert np.isfinite(dt).all() and (dt > 0).all()
    fig, ax = plt.subplots(figsize=(16/2.54, 9/2.54))
    fig.subplots_adjust(left=.14, right=.98, bottom=.20, top=.95)
    bins = np.geomspace(dt.min()*.99, dt.max()*1.01, 75)
    counts, _ = np.histogram(dt, bins=bins)
    assert counts.sum() == len(dt)
    ax.hist(dt, bins=bins, color='#0072B2', alpha=.85)
    ax.axvline(1000/320, color='#D55E00', ls='--', lw=1.5, label='Nominell: 3,125 ms')
    ax.set(xscale='log', yscale='log', xlabel='Paketabstand in ms', ylabel='Anzahl der Paketabst$\\ddot{\\mathrm{a}}$nde')
    ax.grid(alpha=.2, which='major')
    ax.legend(frameon=False, loc='upper right')
    fig.savefig(FIG / 'packet_intervals.pdf')
    plt.close(fig)
    stats = dict(scope='GJWiFi environment 1, validation of fold_test_subject_01; test excluded',
        manifest=str(MANIFEST.relative_to(ROOT)), example_subject=subject,
        channels_zero_based=channels, channel_selection='Fixed antenna1 subcarriers1/15/30, not signal-selected',
        example_selection='First available subject with all six classes and native validation timestamps; within each class window nearest median packet count, ties lexicographic ID',
        amplitude_processing='Existing Hampel-filtered CSI amplitudes, then per-recording and per-channel MinMax matching model loader; no extra smoothing/interpolation',
        native_validation_windows=len(validation), excluded_reconstructed_windows=excluded,
        timing='Unique adjacent packet pairs inside native validation windows, deduplicated across overlapping windows. Not full recording coverage. No transitions across windows/recordings added.',
        unique_packet_intervals=len(dt), histogram_count=int(counts.sum()),
        nominal_interval_ms=1000/320,
        interval_ms={k: float(v) for k, v in dict(min=dt.min(), median=np.median(dt), mean=dt.mean(),
                    p95=np.quantile(dt,.95), p99=np.quantile(dt,.99), max=dt.max()).items()},
        fraction_above_twice_nominal=float(np.mean(dt > 2*1000/320)),
        examples=[dict(label=int(r['label']), activity=NAMES[int(r['label'])], id=r['window_id'],
            recording=r['recording_id'], packets=len(t), duration_seconds=float(t[-1])) for r, x, t in examples])
    (OUT / 'description_statistics.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
