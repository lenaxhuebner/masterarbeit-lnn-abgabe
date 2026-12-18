"""Paired amplitude before/after plots using identical validation examples; PDF only."""
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/nfsfi-amplitude-comparison-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import numpy as np

import run_nfsfi_validation_comparison as base
from plot_nfsfi_results import setup
from visualize_nfsfi_amplitude import NAMES

ROOT = base.ROOT
OUT = ROOT / 'results/nfs_fi/amplitude_normalization_comparison'
FIG = ROOT / 'figures/nfs_fi/normalized_amplitude'

SUBCARRIER_COLORS = {104: '#4664AA', 105: '#DF9B1B', 113: '#009682'}


def set_decimal_comma_yaxis(ax):
    """Use decimal commas and Computer Modern math minus signs on the y-axis."""
    def label(value, position):
        value = 0.0 if value == 0 else value
        text = f'{value:g}'.replace('.', '{,}')
        return r'$\mathdefault{' + text + '}$'
    ax.yaxis.set_major_formatter(FuncFormatter(label))


def compact_traces(examples, channels, xmax, trace_limits,
                   right_key='normalized', right_title='Nach Normalisierung',
                   right_ylabel='Z-Score', filename='amplitude_before_after_traces.pdf'):
    """First five activities, one 16x13.5-cm page; all text remains 12 pt."""
    fig, axes = plt.subplots(5, 2, figsize=(16/2.54, 13.5/2.54),
                             sharex=True, sharey='col')
    fig.subplots_adjust(left=.12, right=.98, bottom=.11, top=.865,
                        hspace=.65, wspace=.38)
    for row, e in enumerate(examples[:5]):
        for col, key in enumerate(['raw', right_key]):
            ax = axes[row, col]
            for channel in channels:
                ax.plot(e['times'], e[key][:, channel], linewidth=.7,
                        marker='.', markersize=1.5, label=f'SC {channel+1}',
                        color=SUBCARRIER_COLORS[channel+1])
            ax.set(xlim=(0, xmax), ylim=trace_limits[col])
            set_decimal_comma_yaxis(ax)
            ax.grid(alpha=.2)
            ax.tick_params(axis='x', which='both', bottom=row == 4)
        axes[row, 0].set_title(NAMES[e['label']], loc='left', pad=2)
    for col, title in enumerate(['Amplitude' if right_key != 'normalized' else 'Vorher', right_title]):
        box = axes[0, col].get_position()
        fig.text((box.x0+box.x1)/2, .925, title, ha='center', va='center')
    axes[2, 0].set_ylabel('Amplitude')
    axes[2, 1].set_ylabel(right_ylabel)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3,
               loc='upper center', bbox_to_anchor=(.54, 1.), frameon=False)
    fig.supxlabel('Zeit in s', y=.015, fontsize=12)
    fig.savefig(FIG / filename)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    setup()
    base.OUT = OUT
    ref = json.loads((ROOT / 'results/nfs_fi/amplitude_diagnostics/report.json').read_text())
    split = json.loads((ROOT / 'results/nfs_fi/overnight_mean_time/target_01/splits.json').read_text())
    allowed = {r['id'] for r in split['target_val']}
    channels = np.array(ref['selected_channels_1based']) - 1
    bundle = base.load_bundle()
    originals = {r['id']: bundle[0][bundle[4][r['id']], :r['packets'], 19:136].copy()
                 for r in ref['examples']}
    bundle, audit = base.feature_control(bundle, 'amplitude_sequence_zscore')
    x, dt, lengths, labels, lookup = bundle
    examples = []
    for r in ref['examples']:
        i = lookup[r['id']]
        n = int(lengths[i])
        assert r['id'] in allowed and n == r['packets'] and labels[i] == r['label']
        raw = originals[r['id']]
        normalized = x[i, :n].copy()
        # Independent check that the displayed pair differs only by the intended transform.
        a = raw.astype(np.float64)
        sd = a.std(0)
        expected = np.divide(a - a.mean(0), sd, out=np.zeros_like(a), where=sd > 1e-8)
        np.testing.assert_allclose(normalized, expected, rtol=1e-6, atol=1e-7)
        times = np.cumsum(dt[i, :n], dtype=np.float64)
        edges = np.r_[0, (times[:-1] + times[1:]) / 2, times[-1] + (times[-1] - times[-2]) / 2]
        examples.append(dict(**r, raw=raw, normalized=normalized, times=times, edges=edges))
    del bundle, x, dt, originals
    xmax = max(e['edges'][-1] for e in examples) * 1.02
    raw_lo = min(float(e['raw'].min()) for e in examples)
    raw_hi = max(float(e['raw'].max()) for e in examples)
    norm_hi = max(float(np.abs(e['normalized']).max()) for e in examples)
    trace_limits = []
    for key in ['raw', 'normalized']:
        low = min(float(e[key][:, channels].min()) for e in examples)
        high = max(float(e[key][:, channels].max()) for e in examples)
        margin = .05 * (high - low)
        trace_limits.append((low - margin, high + margin))

    names = ['amplitude_before_after_traces.pdf', 'amplitude_before_after_heatmaps.pdf']
    for heatmap, name in zip([False, True], names):
        if not heatmap:
            compact_traces(examples, channels, xmax, trace_limits)
            print(FIG / name, flush=True)
            continue
        with PdfPages(FIG / name) as pdf:
            for first in [0, 5]:
                fig, axes = plt.subplots(5, 2, figsize=(16 / 2.54, 25 / 2.54),
                                         sharex=True, sharey='col', layout='constrained')
                if not heatmap:
                    fig.get_layout_engine().set(rect=(0, 0, .97, .94), hspace=.03, wspace=.03)
                images = []
                for row, e in enumerate(examples[first:first + 5]):
                    for col, key in enumerate(['raw', 'normalized']):
                        ax = axes[row, col]
                        if heatmap:
                            image = ax.pcolormesh(e['edges'], np.arange(118) + .5, e[key].T,
                                shading='flat', cmap='viridis' if col == 0 else 'RdBu_r',
                                vmin=raw_lo if col == 0 else -norm_hi,
                                vmax=raw_hi if col == 0 else norm_hi,
                                edgecolors='none', linewidth=0)
                            if row == 0:
                                images.append(image)
                            ax.set_yticks([1, 60, 117])
                            if col == 0:
                                ax.set_ylabel('Subcarrierindex')
                        else:
                            for channel in channels:
                                ax.plot(e['times'], e[key][:, channel], linewidth=.8,
                                        marker='.', markersize=2, label=f'SC {channel + 1}')
                            ax.set_ylim(*trace_limits[col])
                            ax.set_ylabel('Amplitude' if col == 0 else 'Z-Score')
                            ax.grid(alpha=.2)
                        prefix = 'Vorher' if col == 0 else 'Z-Score'
                        ax.set_title(f"{prefix}: {NAMES[e['label']]}")
                        ax.set_xlim(0, xmax)
                for ax in axes[-1]:
                    ax.set_xlabel('Zeit in s')
                if heatmap:
                    for col in [0, 1]:
                        fig.colorbar(images[col], ax=axes[:, col].tolist(), orientation='horizontal',
                                     fraction=.025, pad=.025, label='Amplitude' if col == 0 else 'Z-Score')
                    fig.suptitle(f'NFS-Fi: vor und nach Normalisierung ({first // 5 + 1}/2)')
                else:
                    handles, text = axes[0, 0].get_legend_handles_labels()
                    fig.legend(handles, text, ncol=3, loc='upper center', bbox_to_anchor=(.5, .975), frameon=False)
                    fig.suptitle(f'NFS-Fi: vor und nach Normalisierung ({first // 5 + 1}/2)', y=.995)
                pdf.savefig(fig)
                plt.close(fig)
        print(FIG / name, flush=True)
    base.save(OUT / 'manifest.json', dict(
        feature_control=audit, examples=ref['examples'], selected_channels_1based=(channels + 1).tolist(),
        split='target1 validation; same examples as previous normalized amplitude figures',
        normalization='Per recording and subcarrier population mean/std, epsilon1e-8; exact experimental function; independent numerical check passed',
        raw='Published domain-scaled amplitudes, no extra centering or standardization; not unprocessed CSI',
        timing='Same native packet arrival times in both columns; no resampling, smoothing or time changes',
        scales=dict(raw_heatmap=[raw_lo, raw_hi], normalized_heatmap=[-norm_hi, norm_hi],
                    raw_trace=trace_limits[0], normalized_trace=trace_limits[1],
                    note='Each representation has its own units; scales are fixed across all activities and both pages, no per-panel autoscaling or clipping'),
        pdfs=names, pages_per_pdf={names[0]: 1, names[1]: 2},
        trace_layout=dict(width_cm=16, height_cm=13.5, font_pt=12,
                          displayed_labels=[e['label'] for e in examples[:5]],
                          displayed_example_ids=[e['id'] for e in examples[:5]],
                          selection='First five activities in existing label order; no performance-based selection'),
        limitations='Single recording per activity; does not establish class separability or a timing advantage'))
    readme = FIG / 'README.md'
    old = readme.read_text() if readme.exists() else ''
    marker = '\n## Direkter Vorher-Nachher-Vergleich\n'
    old = old.split(marker)[0]
    readme.write_text(old + marker + '''
- [Drei Subcarrier: vorher und nach Z-Score](amplitude_before_after_traces.pdf)
- [Alle 117 Subcarrier: vorher und nach Z-Score](amplitude_before_after_heatmaps.pdf)

Die Linienabbildung zeigt die ersten fünf Aktivitäten (Push/Pull, Sweeping, Drawing Circle, Zig/Zag und Phone Typing) auf einer kompakten Seite von 16 x 13,5 cm mit Computer Modern Roman in 12 pt. Aktivitätsnamen links gelten für beide Spalten. Die Heatmap-PDF enthält weiterhin zwei Seiten mit jeweils fünf Aktivitäten. Links die veröffentlichten Amplituden ohne zusätzliche Normalisierung, rechts exakt dieselben Pakete nach Z-Score pro Aufnahme und Subcarrier. Links bleibt die ursprüngliche offizielle Skalierung erhalten; es sind keine unverarbeiteten CSI-Rohwerte. Gleiche Beispiele, Subcarrier, Farben der Linien und native Zeitachsen. Je Darstellung feste y- bzw. Farbskalen, weiterhin aus allen zehn Aktivitäten bestimmt; Vorher und Z-Score haben unterschiedliche Skalen. Keine Glättung und kein Abschneiden von Extremwerten.

Provenienz und numerischer Abgleich: results/nfs_fi/amplitude_normalization_comparison/manifest.json.
''')


if __name__ == '__main__':
    main()
