"""Regenerate the requested toy figures, PDF only, at final thesis size."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.visualization.common import MODERATE_3S_VARIABLE_NOISE0P3_PATH
from src.visualization.toy.class_plots import plot_class_examples
from src.visualization.toy.sampling_plots import plot_fixed_duration_comparison
from src.visualization.toy.time_critical_plots import plot_time_critical_dataset
from src.visualization.toy.frequency_plots import plot_frequency_dataset


def source(name):
    """Use the existing archive, without generating or modifying any data."""
    path = ROOT/'data/processed/toy'/name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main():
    for strength in ('strong', 'extreme'):
        name = f'toy_dataset_sine_frequency_{strength}_irregular_3s'
        plot_frequency_dataset(source(f'frequency/{name}.npz'),
                               ROOT/f'figures/toy/frequency/{name}.pdf')
    with np.load(source('toy_dataset_irregular_3s_variable_noise0p3.npz')) as data:
        plot_class_examples(data['times'], data['signals'], data['labels'], data['channel_names'],
            output_path=MODERATE_3S_VARIABLE_NOISE0P3_PATH, lengths=data['lengths'])
        plot_class_examples(data['times'], data['signals'], data['labels'], data['channel_names'],
            output_path=MODERATE_3S_VARIABLE_NOISE0P3_PATH.with_name(
                'toy_dataset_irregular_3s_variable_noise0p3_3x2.pdf'),
            lengths=data['lengths'], n_cols=3)
    plot_fixed_duration_comparison(
        regular_path=source('toy_dataset_regular_3s.npz'),
        moderate_path=source('toy_dataset_irregular_3s.npz'),
        strong_path=source('toy_dataset_strong_irregular_3s.npz'))
    plot_time_critical_dataset(
        source('time_critical/toy_dataset_time_critical.npz'),
        ROOT/'figures/toy/time_critical/toy_dataset_time_critical.pdf',
        'Zeitkritischer Kontrolldatensatz: nur Zeitinformation')
    plot_time_critical_dataset(
        source('time_critical/toy_dataset_time_critical_weak_signal_cues.npz'),
        ROOT/'figures/toy/time_critical/toy_dataset_time_critical_weak_signal_cues.pdf',
        'Zeitkritischer Datensatz mit schwachen Signalhinweisen')


if __name__ == '__main__':
    main()
