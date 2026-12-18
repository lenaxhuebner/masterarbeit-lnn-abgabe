"""Same amplitude packets on native and experimental constant clocks; PDF only."""
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/nfsfi-amplitude-time-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

import run_nfsfi_validation_comparison as base
from plot_nfsfi_results import setup
from visualize_nfsfi_amplitude import NAMES
from plot_nfsfi_amplitude_normalization_comparison import (
    SUBCARRIER_COLORS,
)

ROOT = base.ROOT
FIG = ROOT / 'figures/nfs_fi/amplitude_time_comparison'
OUT = ROOT / 'results/nfs_fi/amplitude_time_comparison'


def compact_native(examples, channels, constant, xmax):
    """All ten activity pairs on one page, retaining 12-point type."""
    low = min(float(e['raw'][:, channels].min()) for e in examples)
    high = max(float(e['raw'][:, channels].max()) for e in examples)
    pad = (high-low)*.05
    fig, axes = plt.subplots(10, 2, figsize=(16/2.54, 25/2.54),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.975, bottom=.065, top=.925,
                        hspace=.65, wspace=.12)
    for row, e in enumerate(examples):
        for col, clock in enumerate(['native', 'constant']):
            ax = axes[row, col]
            for channel in channels:
                ax.plot(e[clock], e['raw'][:, channel], linewidth=.65,
                        marker='.', markersize=1.5, label=f'SC {channel+1}',
                        color=SUBCARRIER_COLORS[channel+1])
            ax.set(xlim=(0, xmax), ylim=(low-pad, high+pad))
            ax.set_yticks([0, .5, 1], ['0,0', '0,5', '1,0'])
            ax.grid(alpha=.2)
            ax.tick_params(axis='x', which='both', bottom=row == 9)
        axes[row, 0].set_title(NAMES[e['label']], loc='left', pad=2)
    for col, title in enumerate(['Echte Abst$\\ddot{\\mathrm{a}}$nde',
                                  f'Konstant: {constant*1000:.2f} ms'.replace('.', ',')]):
        box = axes[0, col].get_position()
        fig.text((box.x0+box.x1)/2, .959, title, ha='center', va='center')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3,
               loc='upper center', bbox_to_anchor=(.54, 1.), frameon=False)
    fig.supxlabel('Zeit seit erstem Paket in s', y=.013, fontsize=12)
    fig.supylabel('Amplitude', x=.012, fontsize=12)
    fig.savefig(FIG / 'amplitude_native_vs_constant.pdf')
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
    })
    base.OUT = OUT
    ref = json.loads((ROOT / 'results/nfs_fi/amplitude_diagnostics/report.json').read_text())
    split = json.loads((ROOT / 'results/nfs_fi/overnight_mean_time/target_01/splits.json').read_text())
    cfg_path = ROOT / 'results/nfs_fi/amplitude_overnight/raw_amplitude_control/target_01/seed_10/cfc_constant/config.json'
    config = json.loads(cfg_path.read_text())
    bundle = base.load_bundle()
    x, dt, lengths, labels, lookup = bundle
    source = [lookup[r['id']] for r in split['source_train']]
    intervals = np.concatenate([dt[i, 1:lengths[i]] for i in source])
    assert np.all(intervals > 0)
    constant = float(np.mean(intervals, dtype=np.float64))
    assert constant == config['timing_control']['constant_seconds']
    # The experiment stores controlled deltas in the float32 dt array.
    stored_constant = float(np.float32(constant))
    allowed = {r['id'] for r in split['target_val']}
    channels = np.array(ref['selected_channels_1based']) - 1
    examples = []
    for r in ref['examples']:
        i = lookup[r['id']]
        n = int(lengths[i])
        assert r['id'] in allowed and n == r['packets'] and labels[i] == r['label']
        native = np.cumsum(dt[i, :n], dtype=np.float64)
        fixed = np.arange(n, dtype=np.float64) * stored_constant
        assert native[0] == fixed[0] == 0
        assert np.all(np.diff(native) > 0)
        examples.append(dict(**r, raw=x[i, :n, 19:136].copy(), native=native, constant=fixed))
    bundle, audit = base.feature_control(bundle, 'amplitude_sequence_zscore')
    for e in examples:
        e['normalized'] = bundle[0][lookup[e['id']], :e['packets']].copy()
        assert e['raw'].shape == e['normalized'].shape == (e['packets'], 117)
    del bundle, x, dt
    xmax = max(float(e[clock][-1]) for e in examples for clock in ['native', 'constant']) * 1.03
    names = dict(raw='amplitude_native_vs_constant.pdf',
                 normalized='normalized_amplitude_native_vs_constant.pdf')
    for key, name in names.items():
        if key == 'raw':
            compact_native(examples, channels, constant, xmax)
            print(FIG / name, flush=True)
            continue
        low = min(float(e[key][:, channels].min()) for e in examples)
        high = max(float(e[key][:, channels].max()) for e in examples)
        pad = (high - low) * .05
        with PdfPages(FIG / name) as pdf:
            for first in [0, 5]:
                fig, axes = plt.subplots(5, 2, figsize=(16 / 2.54, 25 / 2.54),
                                         sharex=True, sharey=True, layout='constrained')
                fig.get_layout_engine().set(rect=(0, 0, .97, .94), hspace=.03, wspace=.03)
                for row, e in enumerate(examples[first:first + 5]):
                    for col, clock in enumerate(['native', 'constant']):
                        ax = axes[row, col]
                        values = e[key][:, channels]
                        for j, channel in enumerate(channels):
                            ax.plot(e[clock], values[:, j], linewidth=.8, marker='.', markersize=2,
                                    color=SUBCARRIER_COLORS[channel + 1], label=f'SC {channel + 1}')
                        title = NAMES[e['label']]
                        if row == 0:
                            header = 'Echte Abstände' if col == 0 else f'Konstant: {constant * 1000:.2f} ms'
                            # Avoid accented glyph substitutions with cmr10.
                            header = header.replace('ä', r'$\ddot{\mathrm{a}}$')
                            title = header + '\n' + title
                        ax.set(title=title, xlim=(0, xmax), ylim=(low-pad, high+pad))
                        ax.grid(alpha=.2)
                        if col == 0:
                            ax.set_ylabel('Amplitude' if key == 'raw' else 'Z-Score')
                for ax in axes[-1]:
                    ax.set_xlabel('Zeit seit erstem Paket in s')
                handles, texts = axes[0, 0].get_legend_handles_labels()
                fig.legend(handles, texts, ncol=3, loc='upper center', bbox_to_anchor=(.5, .975), frameon=False)
                title = 'Amplitude' if key == 'raw' else 'Normalisierte Amplitude'
                fig.suptitle(f'NFS-Fi: {title} und Zeitachse ({first // 5 + 1}/2)', y=.995)
                pdf.savefig(fig)
                plt.close(fig)
        print(FIG / name, flush=True)
    base.save(OUT / 'manifest.json', dict(
        target=1, split='target_val', examples=[dict(
            id=e['id'], label=e['label'], packets=e['packets'],
            native_duration_seconds=float(e['native'][-1]),
            constant_duration_seconds=float(e['constant'][-1])) for e in examples],
        selected_channels_1based=(channels + 1).tolist(),
        selection='Same examples and training-selected subcarriers as previous amplitude plots',
        constant_seconds=constant, stored_constant_float32_seconds=stored_constant,
        constant_source='Mean of all positive source_train intervals; verified against experiment config',
        config=str(cfg_path.relative_to(ROOT)), normalization=audit,
        plotting='Exactly identical amplitudes, order and count in both columns. Only x-coordinates change. No resampling/interpolation, no duration matching. Lines join observed packets.',
        axes='Same time and amplitude limits across columns, activities and pages per PDF',
        raw='Published amplitude values retain original official domain scaling; no extra zscore',
        pdfs=names, font='STIXGeneral 12 pt', width_cm=16,
        raw_layout='One page, ten activity rows and two time-axis columns, 16x25 cm'))
    (FIG / 'README.md').write_text('''# Amplitude mit echten und konstanten Paketabständen

- [Amplitude ohne zusätzlichen Z-Score](amplitude_native_vs_constant.pdf)
- [Amplitude nach Z-Score pro Aufnahme und Subcarrier](normalized_amplitude_native_vs_constant.pdf)

Die PDF ohne zusätzlichen Z-Score zeigt alle zehn Aktivitäten kompakt auf einer Seite (16 x 25 cm); Aktivitätsnamen links gelten für beide Spalten. Gemeinsame Achsenbeschriftungen und eine gemeinsame Legende vermeiden Wiederholungen. Die normalisierte PDF enthält weiterhin zwei Seiten mit je fünf Aktivitäten. Links gemessene Paketankunftszeiten, rechts konstante Abstände von ca. 23,02 ms. Der konstante Wert ist exakt derselbe wie im Trainingsvergleich für Zielperson 1 und stammt ausschließlich aus positiven Quelltrainingsintervallen.

Beide Spalten enthalten exakt dieselben Amplitudenwerte, Pakete und dieselbe Reihenfolge. Nur die Zeitkoordinaten ändern sich. Insbesondere wird die Dauer nicht künstlich gleichgesetzt: Bei konstantem Abstand ist sie (Paketanzahl minus 1) mal 23,02 ms. Keine Neuabtastung, Glättung oder neuen Messwerte; Linien verbinden Pakete. Gemeinsame Achsengrenzen für alle Aktivitäten und beide Spalten.

Dieselben Validierungsbeispiele der Zielperson 1 und Subcarrier 104, 105, 113 wie zuvor. Unveränderte veröffentlichte Amplituden behalten die offizielle Skalierung; es sind keine unverarbeiteten CSI-Rohwerte. Die zweite PDF nutzt exakt die zusätzliche experimentelle Normalisierung pro Aufnahme und Subcarrier. Keine Normalisierung pro Aktivitätsklasse.

Alle PDFs: Breite 16 cm, Computer Modern Roman 12 pt. Provenienz, Beispiel-IDs und Dauervergleich: results/nfs_fi/amplitude_time_comparison/manifest.json. Die Darstellung erklärt die Eingabekontrolle; sie belegt keinen Modellvorteil.
''')


if __name__ == '__main__':
    main()
