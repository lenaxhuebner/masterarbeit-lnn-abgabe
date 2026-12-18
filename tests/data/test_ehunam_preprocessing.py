from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.data.ehunam.preprocessing import (
    prepare_recording,
    processed_phase_lrt_path,
    processed_recording_paths,
)
from src.data.ehunam.phase import sanitize_phase_lrt


def test_phase_lrt_removes_a_framewise_linear_phase_trend() -> None:
    carriers = np.arange(1, 9, dtype=np.float64)
    phases = np.stack((0.2 * carriers + 0.7, -0.4 * carriers + 2.1))
    csi = np.exp(1j * phases)

    sanitized = sanitize_phase_lrt(csi)

    np.testing.assert_allclose(sanitized, 0.0, atol=1e-6)


def test_prepare_recording_writes_memory_mappable_active_amplitudes(
    tmp_path: Path,
) -> None:
    relative_path = Path("irregular/MC1_05_1_HAR_a_W_#_#_01.mat")
    raw_path = tmp_path / "raw" / relative_path
    raw_path.parent.mkdir(parents=True)
    csi = np.ones((4, 256), dtype=np.complex128) * (3 + 4j)
    savemat(
        raw_path,
        {
            "CSI": csi,
            "TimeStamp": [[10.0], [10.2], [-1.0], [10.7]],
            "RSSI": [[-50], [-50], [-50], [-50]],
            "BW": 80,
            "Subcarriers": 256,
        },
    )
    processed_root = tmp_path / "processed"

    metadata = prepare_recording(raw_path, relative_path, processed_root)

    amplitudes_path, times_path = processed_recording_paths(
        relative_path, processed_root
    )
    amplitudes = np.load(amplitudes_path, mmap_mode="r")
    times = np.load(times_path, mmap_mode="r")
    assert amplitudes.shape == (3, 241)
    assert amplitudes.dtype == np.float32
    np.testing.assert_allclose(amplitudes, 5.0)
    np.testing.assert_allclose(times, [0.0, 0.2, 0.7])
    assert metadata["valid_frame_count"] == 3
    assert metadata["active_subcarrier_count"] == 241


def test_prepare_recording_optionally_caches_framewise_lrt_phase(
    tmp_path: Path,
) -> None:
    relative_path = Path("irregular/MC1_05_1_HAR_a_W_#_#_01.mat")
    raw_path = tmp_path / "raw" / relative_path
    raw_path.parent.mkdir(parents=True)
    csi = np.ones((3, 256), dtype=np.complex128) * np.exp(1j * 0.75)
    savemat(
        raw_path,
        {
            "CSI": csi,
            "TimeStamp": [[0.0], [0.2], [0.5]],
            "RSSI": [[-50], [-50], [-50]],
            "BW": 80,
            "Subcarriers": 256,
        },
    )
    processed_root = tmp_path / "processed"

    metadata = prepare_recording(
        raw_path,
        relative_path,
        processed_root,
        include_phase_lrt=True,
    )

    phase = np.load(processed_phase_lrt_path(relative_path, processed_root))
    assert phase.shape == (3, 241)
    assert phase.dtype == np.float32
    np.testing.assert_allclose(phase, 0.0, atol=1e-6)
    assert metadata["phase_lrt_bytes"] > 0
