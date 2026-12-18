"""Paired amplitudes and experimental adjacent differences, PDF only."""
import json
import numpy as np

import plot_nfsfi_amplitude_normalization_comparison as plotting
import run_nfsfi_validation_comparison as base
from plot_nfsfi_results import setup

ROOT = base.ROOT
FIG = ROOT / 'figures/nfs_fi/amplitude_difference_comparison'
OUT = ROOT / 'results/nfs_fi/amplitude_difference_comparison'


def three_column_traces(examples, channels, xmax, limits):
    plt = plotting.plt
    fig, axes = plt.subplots(5, 3, figsize=(16/2.54, 13.5/2.54), sharex=True)
    fig.subplots_adjust(left=.12, right=.975, bottom=.11, top=.83,
                        hspace=.65, wspace=.30)
    for row, e in enumerate(examples[:5]):
        for col, (key, clock) in enumerate([('raw', 'times'), ('difference', 'times'),
                                            ('difference', 'constant_times')]):
            ax = axes[row, col]
            for channel in channels:
                ax.plot(e[clock], e[key][:, channel], linewidth=.7,
                        marker='.', markersize=1.5, label=f'SC {channel+1}',
                        color=plotting.SUBCARRIER_COLORS[channel+1])
            ax.set(xlim=(0, xmax), ylim=limits[0 if col == 0 else 1])
            plotting.set_decimal_comma_yaxis(ax)
            ax.grid(alpha=.2)
            ax.tick_params(axis='x', which='both', bottom=row == 4, labelbottom=row == 4)
            ax.tick_params(axis='y', pad=1, labelleft=col != 2)
        axes[row, 0].set_title(plotting.NAMES[e['label']], loc='left', pad=2)
    headers = ['Amplitude\nechte Abst$\\ddot{\\mathrm{a}}$nde',
               'Differenz\nechte Abst$\\ddot{\\mathrm{a}}$nde',
               'Differenz\nkonstante Abst$\\ddot{\\mathrm{a}}$nde']
    for col, title in enumerate(headers):
        box = axes[0, col].get_position()
        fig.text((box.x0+box.x1)/2, .915, title, ha='center', va='center', linespacing=1.15)
    axes[2, 0].set_ylabel('Amplitude')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3,
               loc='upper center', bbox_to_anchor=(.54, 1.), frameon=False)
    fig.supxlabel('Zeit in s', y=.015, fontsize=12)
    fig.savefig(FIG / 'amplitude_vs_difference_traces.pdf')
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    base.OUT = OUT
    ref = json.loads((ROOT / 'results/nfs_fi/amplitude_diagnostics/report.json').read_text())
    split = json.loads((ROOT / 'results/nfs_fi/overnight_mean_time/target_01/splits.json').read_text())
    allowed = {r['id'] for r in split['target_val']}
    channels = np.array(ref['selected_channels_1based'])-1
    bundle = base.load_bundle()
    source = [bundle[4][r['id']] for r in split['source_train']]
    constant = float(np.mean(np.concatenate([bundle[1][i, 1:bundle[2][i]] for i in source]), dtype=np.float64))
    config = json.loads((ROOT / 'results/nfs_fi/amplitude_overnight/raw_amplitude_control/target_01/seed_10/cfc_constant/config.json').read_text())
    assert constant == config['timing_control']['constant_seconds']
    original = {r['id']: bundle[0][bundle[4][r['id']], :r['packets'], 19:136].copy()
                for r in ref['examples']}
    bundle, audit = base.feature_control(bundle, 'amplitude_difference')
    x, dt, lengths, labels, lookup = bundle
    examples = []
    for row in ref['examples']:
        i = lookup[row['id']]
        n = int(lengths[i])
        assert row['id'] in allowed and n == row['packets'] and labels[i] == row['label']
        raw = original[row['id']]
        difference = x[i, :n, :117].copy()
        expected = np.diff(raw.astype(np.float64), axis=0, prepend=raw[:1].astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(difference, expected)
        assert not difference[0].any() and not x[i, :n, 117].any()
        times = np.cumsum(dt[i, :n], dtype=np.float64)
        assert times[0] == 0 and np.all(np.diff(times) > 0)
        end_edge = times[-1]+(times[-1]-times[-2])/2
        constant_times = np.arange(n, dtype=np.float64)*float(np.float32(constant))
        examples.append(dict(**row, raw=raw, difference=difference, times=times,
                             constant_times=constant_times, end_edge=end_edge))
    del bundle, x, dt, original
    xmax = max(max(e['end_edge'], e['constant_times'][-1]) for e in examples[:5])*1.02
    low = min(float(e['raw'][:, channels].min()) for e in examples)
    high = max(float(e['raw'][:, channels].max()) for e in examples)
    margin = .05*(high-low)
    max_difference = max(float(np.abs(e['difference'][:, channels]).max()) for e in examples)*1.05
    limits = [(low-margin, high+margin), (-max_difference, max_difference)]
    plotting.FIG = FIG
    name = 'amplitude_vs_difference_traces.pdf'
    three_column_traces(examples, channels, xmax, limits)
    base.save(OUT / 'manifest.json', dict(feature_control=audit,
        target=1, split='target_val', selected_channels_1based=(channels+1).tolist(),
        examples=[{k: e[k] for k in ['id', 'label', 'packets']} for e in examples[:5]],
        selection='Same first five activity examples and source-training-selected channels as amplitude_before_after_traces.pdf; not selected by outcome',
        raw='Published domain-scaled amplitude, no extra zscore; not unprocessed CSI',
        difference='Exact experimental feature function verified independently: current minus previous amplitude, first vector zero, no division by dt; dummy channel not plotted',
        timing='Columns1/2: native coordinates. Column3: exactly same differences as column2 on constant time coordinates. Packet count and order unchanged; no interpolation or extra smoothing.',
        constant_seconds=constant, constant_source='Positive source_train mean, verified against experiment config; stored as float32 before plotting',
        columns=['Amplitude, native time', 'Adjacent amplitude difference, native time', 'Same adjacent difference, constant time'],
        scales=dict(raw=limits[0], difference=limits[1],
            scope='Fixed across displayed activities, computed over same ten reference examples as other figures; differences symmetric around zero'),
        x_axis=dict(max_seconds=float(xmax), scope='Common limit based only on the five displayed activities, including their constant-time versions'),
        pdf=str((FIG/name).relative_to(ROOT)), width_cm=16, height_cm=13.5,
        font='Computer Modern Roman 12 pt', independent_transform_check='Passed for all ten reference examples'))
    (FIG / 'README.md').write_text('''# Amplitude und Amplitudendifferenz

[Vergleich als PDF](amplitude_vs_difference_traces.pdf)

Fünf Aktivitäten von Zielperson 1: Push/Pull, Sweeping, Drawing Circle,
Zig/Zag und Phone Typing. Dieselben Validierungsaufnahmen und Subcarrier
104, 105 und 113 wie in der kompakten Vorher-Nachher-Normalisierungsabbildung.
Aktivitätsnamen links gelten für beide Spalten.

Links veröffentlichte, domänenweise skalierte Amplituden ohne zusätzlichen
Z-Score; Mitte exakt die im Experiment verwendeten Differenzen aufeinander-
folgender Pakete mit echten Zeitabständen. Rechts dieselben Differenzwerte
wie in der Mitte, auf der konstanten Zeitachse mit ca. 23,02 ms pro Schritt.
Der konstante Wert stammt aus positiven Quelltrainingsabständen, wie im
Experiment. Keine erneute Differenzbildung oder Interpolation in der rechten
Spalte. Gesamtdauern können daher abweichen. Der erste Differenzvektor ist
null. Keine Division durch den Zeitabstand. Die Differenz wird beim Zeitpunkt
des späteren Pakets gezeichnet. Gleiche Paketanzahl und Reihenfolge, keine
Neuabtastung oder zusätzliche Glättung. Linien verbinden Punkte. Der
zusätzliche Nullkanal der Modelle wird nicht gezeigt.

Je Spalte feste y-Grenzen über alle fünf Aktivitäten; für Vergleichbarkeit
aus allen zehn bisherigen Referenzbeispielen bestimmt. Die rechte Achse
ist symmetrisch um null und für beide Differenzspalten identisch. Die linke
Amplitudenspalte besitzt eine eigene y-Skala. Gemeinsame x-Grenzen,
auf die fünf gezeigten Aktivitäten und deren konstante Zeitachsen begrenzt,
damit die Kurven den verfügbaren Platz besser ausnutzen.
Einzelbeispiele belegen keine allgemeine Trennbarkeit von Aktivitäten.

Eine Seite, 16 x 13,5 cm, Computer Modern Roman in 12 pt, ausschließlich PDF.
Skript: `scripts/plot_nfsfi_amplitude_difference_comparison.py`.
Provenienz: `results/nfs_fi/amplitude_difference_comparison/manifest.json`.
''')
    print(FIG/name, flush=True)


if __name__ == '__main__':
    main()
