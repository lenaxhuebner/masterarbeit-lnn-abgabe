from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data.ehunam.loading import EHUNAMMetadata, EHUNAMRecording
from src.visualization.ehunam.overview import plot_recording_overview


def test_plot_recording_overview_writes_pdf(tmp_path: Path) -> None:
    timestamps = np.array([0.0, 0.1, -1.0, 0.2, 0.3])
    recording = EHUNAMRecording(
        metadata=EHUNAMMetadata(
            path=Path("regular/MC1_01A_1_HAR_a_J_#_#_01.mat"),
            sampling="regular",
            environment="01A",
            receiver_from_filename=1,
            subject="a",
            activity="J",
            bandwidth_mhz=20,
            subcarriers=64,
        ),
        csi=np.arange(320).reshape(5, 64).astype(complex) + 1j,
        timestamps=timestamps,
        rssi=np.array([-50, -51, -52, -53, -54]),
        valid_timestamp_mask=np.array([True, True, False, True, True]),
    )
    output = tmp_path / "overview.pdf"

    result = plot_recording_overview(recording, output, max_points=3)

    assert result == output
    assert output.read_bytes().startswith(b"%PDF")
    assert not plt.get_fignums()
