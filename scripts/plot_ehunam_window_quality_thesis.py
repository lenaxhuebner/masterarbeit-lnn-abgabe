"""Regenerate the window-quality PDF without creating CSV files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.analyze_ehunam_window_quality import read_window_manifest, plot_window_quality


if __name__ == '__main__':
    rows = read_window_manifest(ROOT / 'data/manifests/ehunam/loso/fold_test_f.csv')
    assert len(rows) == len({row['window_id'] for row in rows}) == 16680
    plot_window_quality(rows, ROOT / 'figures/ehunam/window_quality_analysis.pdf')
