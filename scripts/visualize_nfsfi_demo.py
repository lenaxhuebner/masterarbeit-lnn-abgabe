"""Visualize official processed NFS-Fi inputs and verified native times; PDF only."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/processed/nfs_fi/ratio_features'
OUT = ROOT / 'figures/nfs_fi/official_demo_data_overview.pdf'


def main():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['cmr10'],
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'figure.titlesize': 12,
    })
    all_lengths, all_dt = [], []
    for domain in range(1, 6):
        with (CACHE / f'domain_{domain:02d}_samples.csv').open() as f:
            rows = list(csv.DictReader(f))
        times = np.load(CACHE / f'domain_{domain:02d}_times.npy', mmap_mode='r')
        for row in rows:
            t = np.asarray(times[int(row['frame_start']):int(row['frame_stop'])], dtype=float)
            all_lengths.append(len(t))
            all_dt.append(np.diff(t) * 1000)
        if domain == 1:
            first = rows[0]
            sample_times = np.array(times[:int(first['frame_stop'])], dtype=float)
            sample_times -= sample_times[0]

    mat = loadmat(ROOT / 'data/raw/nfs_fi/official_processed_demo/Domain1_for_py_dataset.mat')
    x = mat['data'][0, 0]
    n = len(sample_times)
    assert int(np.argmax(mat['label'][0, 0])) == int(first['label']) == 0
    assert n <= 240 and np.all(x[n:] == -1)
    dt = np.diff(sample_times)
    expected = np.column_stack([
        f(np.r_[0, dt] * 10 / 2 ** (2 * k / 16))
        for k in range(1, 9) for f in (np.sin, np.cos)])
    assert np.max(np.abs(x[:n, :16] - expected)) < 1e-5

    OUT.parent.mkdir(parents=True, exist_ok=True)
    # Keep the two figures as independent PDF artifacts.
    fig, ax = plt.subplots(figsize=(16 / 2.54, 1.65), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=.01, h_pad=.01)
    ax.eventplot(sample_times, lineoffsets=0, linelengths=0.8, colors="#4664AA")
    ax.set(yticks=[], ylabel='Pakete', xlabel='Zeit seit erstem Paket in s',
           xlim=(-0.02, sample_times[-1] + 0.02), ylim=(-0.65, 0.65))
    fig.savefig(OUT.with_name('official_demo_packet_arrivals.pdf'))
    plt.close(fig)

    intervals = np.concatenate(all_dt)
    lengths = np.asarray(all_lengths)
    fig, ax = plt.subplots(1, 2, figsize=(16 / 2.54, 2.8), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=.01, h_pad=.01, wspace=.03)
    ax[0].hist(lengths, bins=40, color='#4664AA', edgecolor='white')
    ax[0].set(xlabel='Pakete pro Sequenz', ylabel='Anzahl Sequenzen',
              title=r'Sequenzl$\ddot{\mathrm{a}}$ngen')
    assert np.all(intervals > 0)
    ax[1].hist(intervals, bins=np.geomspace(intervals.min(), intervals.max(), 65), color='#4664AA', edgecolor='white')
    ax[1].set(xlabel='Paketabstand in ms', ylabel='Anzahl Intervalle',
              xscale='log', title=r'Paketabst$\ddot{\mathrm{a}}$nde')
    fig.savefig(OUT.with_name('official_demo_sequence_statistics.pdf'))
    plt.close(fig)
    print(OUT.with_name('official_demo_packet_arrivals.pdf'))
    print(OUT.with_name('official_demo_sequence_statistics.pdf'))
    print(f'sample_packets={n}, sample_duration_s={sample_times[-1]:.6f}, sequences={len(lengths)}')


if __name__ == '__main__':
    main()
