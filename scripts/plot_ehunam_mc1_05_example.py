"""Plot an unsmoothed five-second, single-subcarrier MC1_05 example."""
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ehunam.loading import load_recording
from src.visualization.ehunam.overview import plot_recording_overview


def main():
    recording = load_recording(
        ROOT / 'data/raw/ehunam/irregular/MC1_05_1_HAR_a_J_#_#_01.mat')
    end = recording.valid_timestamps[0] + 5.0
    excerpt = replace(recording, valid_timestamp_mask=(
        recording.valid_timestamp_mask & (recording.timestamps <= end)))
    plot_recording_overview(excerpt, ROOT / 'figures/ehunam/csi_mc1_05_example.pdf',
                            subcarrier_count=1)


if __name__ == '__main__':
    main()
