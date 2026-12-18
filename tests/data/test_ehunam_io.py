from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from src.data.ehunam.loading import (
    active_subcarrier_indices,
    load_recording,
    parse_recording_path,
    timestamp_validity_mask,
)


def test_parse_recording_path() -> None:
    metadata = parse_recording_path(
        Path("regular/MC1_01A_3_HAR_b_J_#_#_01.mat")
    )
    assert metadata.sampling == "regular"
    assert metadata.environment == "01A"
    assert metadata.receiver_from_filename == 3
    assert metadata.subject == "b"
    assert metadata.activity == "J"


def test_load_recording_selects_and_validates_fields(tmp_path: Path) -> None:
    folder = tmp_path / "irregular"
    folder.mkdir()
    path = folder / "MC1_01B_1_HAR_a_S_#_#_01.mat"
    csi = np.ones((3, 2), dtype=np.complex128) * (1 + 2j)
    savemat(path, {"CSI": csi, "TimeStamp": [[0.0], [0.1], [0.3]], "RSSI": [[-50], [-51], [-52]]})

    recording = load_recording(path)

    np.testing.assert_array_equal(recording.csi, csi)
    np.testing.assert_allclose(recording.timestamps, [0.0, 0.1, 0.3])
    np.testing.assert_allclose(recording.rssi, [-50, -51, -52])


def test_recording_builds_aligned_relative_time_index(tmp_path: Path) -> None:
    folder = tmp_path / "irregular"
    folder.mkdir()
    path = folder / "MC1_01B_1_HAR_a_S_#_#_01.mat"
    csi = np.arange(10).reshape(5, 2).astype(np.complex128)
    savemat(
        path,
        {
            "CSI": csi,
            "TimeStamp": [[10.0], [10.1], [-1.0], [10.4], [10.3]],
            "RSSI": [[-50], [-51], [-99], [-52], [-98]],
        },
    )

    recording = load_recording(path)

    # Die ungueltigen Rohframes 2 und 4 werden in allen Datenquellen entfernt.
    np.testing.assert_array_equal(recording.valid_frame_indices, [0, 1, 3])
    np.testing.assert_array_equal(recording.valid_csi, csi[[0, 1, 3]])
    np.testing.assert_allclose(recording.valid_rssi, [-50, -51, -52])
    np.testing.assert_allclose(recording.relative_times, [0.0, 0.1, 0.4])
    np.testing.assert_allclose(recording.delta_times, [0.0, 0.1, 0.3])


def test_parse_recording_path_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="supported EHUNAM"):
        parse_recording_path("regular/unknown.mat")


def test_timestamp_validity_mask_rejects_bad_chronology() -> None:
    timestamps = np.array([0.0, 0.1, -2.0, 0.2, 0.15, np.nan, 0.3])

    np.testing.assert_array_equal(
        timestamp_validity_mask(timestamps),
        [True, True, False, True, False, False, True],
    )


def test_active_subcarrier_indices_match_ehunam_reference_masks() -> None:
    regular = active_subcarrier_indices(64, 20)
    irregular = active_subcarrier_indices(256, 80)

    assert regular.size == 56
    assert irregular.size == 241
    assert not np.isin([0, 1, 2, 3, 32, 61, 62, 63], regular).any()
    assert not np.isin(np.r_[0:6, 127:131, 251:256], irregular).any()


def test_active_subcarrier_indices_reject_unknown_layout() -> None:
    with pytest.raises(ValueError, match="Unsupported EHUNAM subcarrier layout"):
        active_subcarrier_indices(128, 40)
