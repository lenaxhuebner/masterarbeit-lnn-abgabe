"""Plot pooled packet intervals from single-activity MC1_05/06 recordings."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.io import loadmat
from src.data.ehunam.loading import parse_recording_path, timestamp_validity_mask
from src.data.ehunam.manifest import SINGLE_LABEL_ACTIVITIES
from src.visualization.common import PLOT_COLORS, plt, save_figure, use_ascii_tick_labels


def main():
    intervals = {'05': [], '06': []}
    files = {'05': [], '06': []}
    for path in sorted((ROOT / 'data/raw/ehunam/irregular').glob('MC1_0[56]_*.mat')):
        metadata = parse_recording_path(path)
        if metadata.activity not in SINGLE_LABEL_ACTIVITIES:
            continue
        timestamps = np.asarray(loadmat(path, variable_names=['TimeStamp'],
                                        simplify_cells=True)['TimeStamp'], dtype=float).reshape(-1)
        valid = timestamps[timestamp_validity_mask(timestamps)]
        deltas = np.diff(valid) * 1000
        intervals[metadata.environment].append(deltas[deltas > 0])
        files[metadata.environment].append(path.name)
    values = {key: np.concatenate(parts) for key, parts in intervals.items()}
    pooled = np.concatenate(list(values.values()))
    upper = float(np.quantile(pooled, .99))
    display_quantile = .97
    display_upper = float(np.quantile(pooled, display_quantile))
    bins = np.linspace(0, upper, 61)
    fig, ax = plt.subplots()
    statistics = {'histogram_quantile': .99, 'histogram_upper_ms': upper,
                  'display_quantile': display_quantile,
                  'display_upper_ms': display_upper,
                  'display_excluded_percent': float(np.mean(pooled > display_upper) * 100),
                  'pooled_median_ms': float(np.median(pooled)),
                  'sets': {}}
    ax.hist(pooled, bins=bins, weights=np.full(len(pooled), 100 / len(pooled)),
            color=PLOT_COLORS[0], edgecolor='white', linewidth=.3)
    for key, deltas in values.items():
        statistics['sets'][key] = {
            'recordings': len(files[key]), 'intervals': len(deltas),
            'median_ms': float(np.median(deltas)),
            'p995_ms': float(np.quantile(deltas, .995)),
            'excluded_percent': float(np.mean(deltas > upper) * 100),
            'display_excluded_percent': float(np.mean(deltas > display_upper) * 100),
            'files': files[key]}
    ax.set_xlim(0, display_upper)
    ax.set_ylabel('Anteil in %')
    ax.grid(axis='y', alpha=.25)
    use_ascii_tick_labels(ax)
    output = ROOT / 'figures/ehunam/sampling_irregular.pdf'
    save_figure(fig, output)
    plt.close(fig)
    output.with_suffix('.json').write_text(json.dumps(statistics, indent=2) + '\n')
    print({key: {k: v for k, v in stats.items() if k != 'files'}
           for key, stats in statistics['sets'].items()}, flush=True)


if __name__ == '__main__':
    main()
