"""Restyle the window analysis using exactly its recorded source selection."""
import csv
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.analyze_ehunam_windows import create_window_analysis


def main():
    selected = {}
    # Explicit source selection keeps regeneration independent of deleted CSVs.
    for activity in ('W', 'S', 'J', 'T', 'G', 'F'):
        group = f'irregular/MC1_05_HAR_a_{activity}_#_#_01'
        selected[group] = dict(recording_group_id=group, receiver=1, subject='a',
            activity=activity, split='train',
            relative_path=f'irregular/MC1_05_1_HAR_a_{activity}_#_#_01.mat')
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp) / 'selection.csv'
        fields = ['relative_path', 'recording_group_id', 'receiver', 'activity', 'subject', 'split']
        with manifest.open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selected.values())
        create_window_analysis(manifest_path=manifest, data_root=ROOT/'data/raw/ehunam',
            output_path=ROOT/'figures/ehunam/window_length_analysis.pdf',
            metrics_path=Path(temp)/'metrics.csv')


if __name__ == '__main__':
    main()
