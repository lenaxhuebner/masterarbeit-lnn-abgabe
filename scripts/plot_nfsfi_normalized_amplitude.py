"""Show exact experimental sequence-zscore amplitudes by activity; PDF only."""
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/nfsfi-normalized-amplitude-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import run_nfsfi_validation_comparison as base
from plot_nfsfi_results import setup
from visualize_nfsfi_amplitude import NAMES

ROOT = base.ROOT
FIG = ROOT / 'figures/nfs_fi/normalized_amplitude'
OUT = ROOT / 'results/nfs_fi/normalized_amplitude_visualization'


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    base.OUT = OUT
    reference = json.loads((ROOT / 'results/nfs_fi/amplitude_diagnostics/report.json').read_text())
    split = json.loads((ROOT / 'results/nfs_fi/overnight_mean_time/target_01/splits.json').read_text())
    allowed = {r['id'] for r in split['target_val']}
    bundle, audit = base.feature_control(base.load_bundle(), 'amplitude_sequence_zscore')
    x, dt, lengths, labels, lookup = bundle
    channels = np.array(reference['selected_channels_1based']) - 1
    examples = []
    for record in reference['examples']:
        assert record['id'] in allowed
        i = lookup[record['id']]
        n = int(lengths[i])
        assert int(labels[i]) == record['label'] and n == record['packets']
        a = x[i, :n].copy()
        assert np.max(np.abs(a.mean(0))) < 1e-5
        assert np.max(np.abs(a.std(0) - 1)) < 1e-5
        examples.append(dict(**record, amplitude=a,
                             times=np.cumsum(dt[i, :n], dtype=np.float64)))
    del bundle, x, dt
    xmax = max(e['times'][-1] for e in examples) * 1.02
    limit = max(float(np.abs(e['amplitude']).max()) for e in examples)

    fig, axes = plt.subplots(5, 2, figsize=(16 / 2.54, 25 / 2.54),
                             sharex=True, sharey=True, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1, .94), hspace=.03, wspace=.03)
    for ax, e in zip(axes.flat, examples):
        for j, channel in enumerate(channels):
            ax.plot(e['times'], e['amplitude'][:, channel], linewidth=.8,
                    marker='.', markersize=2, label=f'SC {channel + 1}')
        ax.set_title(f"{NAMES[e['label']]} ({e['packets']} Pakete)")
        ax.axhline(0, color='grey', linewidth=.5, alpha=.5)
        ax.set_xlim(0, xmax)
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel('Zeit in s')
    for ax in axes[:, 0]:
        ax.set_ylabel('Normierte\nAmplitude')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=3, loc='upper center', bbox_to_anchor=(.5, .975), frameon=False)
    fig.suptitle('NFS-Fi: normalisierte Amplituden', y=.995)
    fig.savefig(FIG / 'normalized_activity_traces.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(5, 2, figsize=(16 / 2.54, 26 / 2.54),
                             sharex=True, sharey=True, layout='constrained')
    for ax, e in zip(axes.flat, examples):
        times = e['times']
        # Midpoints delimit the display cells; original observations are not resampled.
        edges = np.r_[0, (times[:-1] + times[1:]) / 2, times[-1] + (times[-1] - times[-2]) / 2]
        image = ax.pcolormesh(edges, np.arange(118) + .5, e['amplitude'].T,
                              shading='flat', cmap='RdBu_r', vmin=-limit, vmax=limit,
                              linewidth=0, edgecolors='none')
        ax.set(title=f"{NAMES[e['label']]} ({e['packets']} Pakete)",
               xlim=(0, max(xmax, edges[-1])), yticks=[1, 60, 117])
    for ax in axes[-1]:
        ax.set_xlabel('Zeit in s')
    for ax in axes[:, 0]:
        ax.set_ylabel('Subcarrierindex')
    fig.colorbar(image, ax=axes.ravel().tolist(), orientation='horizontal',
                 fraction=.025, pad=.025, label='Normierte Amplitude')
    fig.suptitle('NFS-Fi: alle 117 Subcarrier nach Z-Score')
    fig.savefig(FIG / 'normalized_activity_heatmaps.pdf')
    plt.close(fig)

    base.save(OUT / 'manifest.json', dict(
        feature_control=audit, target=1, split='target_val',
        selection='Exactly the existing amplitude-diagnostics examples: one per class near median duration/variance rank; not selected for normalized appearance',
        examples=[{k: v for k, v in e.items() if k not in ['amplitude', 'times']} for e in examples],
        selected_channels_1based=(channels + 1).tolist(),
        channel_selection='Existing source-training variance selection, unchanged from earlier amplitude figures',
        timing='Native packet times; lines connect observations. Heatmap cell boundaries are time midpoints, not resampling or interpolation.',
        color_limit=limit, color_scaling='Same symmetric scale over all examples, full value range without clipping',
        normalization='Exact training feature_control: population mean/std within each recording and subcarrier, epsilon1e-8; excludes padding, no class statistics',
        limitations='One validation recording per activity, target1; visual patterns are not evidence of classification/generalization',
        pdfs=['normalized_activity_traces.pdf', 'normalized_activity_heatmaps.pdf']))
    (FIG / 'README.md').write_text('''# Normalisierte Amplituden pro Aktivität

- [Zeitverläufe von drei Subcarriern](normalized_activity_traces.pdf)
- [Alle 117 Subcarrier als Heatmaps](normalized_activity_heatmaps.pdf)

Je Aktivität dieselbe einzelne Validierungsaufnahme von Zielperson 1 wie in den bisherigen Amplitudenabbildungen. Subcarrier 104, 105 und 113 wurden zuvor anhand der Quelltrainingsdaten ausgewählt und unverändert übernommen. Keine Testaufnahmen.

Die Normalisierung entspricht exakt dem Experiment: pro Aufnahme und Subcarrier wird der Mittelwert abgezogen und durch die Populationsstandardabweichung geteilt. Padding wird ausgeschlossen. **Es erfolgt keine Normalisierung anhand der Aktivitätsklasse.** Mittelwert und Standardabweichung liegen für jeden dargestellten Subcarrier bei 0 bzw. 1.

Die x-Achse nutzt gemessene Paketankunftszeiten. Linien verbinden Messpunkte. Heatmap-Zellgrenzen liegen zwischen den Paketzeitpunkten; keine zeitliche Neuabtastung. Einheitliche Farbskala über alle Aktivitäten ohne abgeschnittene Extremwerte. Die normalisierte Amplitude ist dimensionslos.

PDF-Breite 16 cm, Computer Modern Roman, 12 pt. Beispiel-IDs und Normalisierungsprüfung: results/nfs_fi/normalized_amplitude_visualization/manifest.json. Einzelbeispiele belegen keine allgemeine Trennbarkeit der Klassen.
''')
    print('PDFs saved:', FIG, flush=True)


if __name__ == '__main__':
    main()
