from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.data.ehunam.windowing import (
    create_time_windows,
    create_window_rows,
    load_relative_times,
)


def test_time_windows_use_seconds_and_half_open_boundaries() -> None:
    times = np.array([0.0, 0.2, 0.8, 1.0, 1.4, 1.9, 2.05])

    windows = create_time_windows(times, window_seconds=1.0)

    assert len(windows) == 2
    assert windows[0]["valid_frame_start"] == 0
    assert windows[0]["valid_frame_stop"] == 3
    assert windows[0]["frame_count"] == 3
    # Der Frame bei exakt 1,0 s gehoert nur in das zweite Fenster.
    assert windows[1]["valid_frame_start"] == 3
    assert windows[1]["valid_frame_stop"] == 6
    assert windows[1]["frame_count"] == 3


def test_partial_final_window_is_optional() -> None:
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.1])

    complete = create_time_windows(times, 1.0)
    with_partial = create_time_windows(times, 1.0, include_partial=True)

    assert len(complete) == 2
    assert len(with_partial) == 3
    assert with_partial[-1]["frame_count"] == 2


def test_load_relative_times_removes_invalid_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "recording.mat"
    savemat(path, {"TimeStamp": [[10.0], [10.2], [-1.0], [10.8], [10.7]]})

    times = load_relative_times(path)

    np.testing.assert_allclose(times, [0.0, 0.2, 0.8])


def test_load_relative_times_truncates_export_time_outlier(tmp_path: Path) -> None:
    raw_path = tmp_path / "unused.mat"
    cached_path = tmp_path / "relative_times.npy"
    np.save(cached_path, np.array([0.0, 0.2, 3.4, 430_000_000.0]))

    times = load_relative_times(raw_path, cached_path)

    np.testing.assert_allclose(times, [0.0, 0.2, 3.4])


def test_window_rows_preserve_recording_group_before_splitting(tmp_path: Path) -> None:
    relative_path = "irregular/MC1_05_1_HAR_a_W_#_#_01.mat"
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True)
    savemat(path, {"TimeStamp": np.arange(0.0, 2.1, 0.1)})
    manifest_row = {
        "relative_path": relative_path,
        "recording_group_id": "irregular/MC1_05_HAR_a_W_#_#_01",
        "sampling": "irregular",
        "set": "05",
        "receiver": "1",
        "subject": "a",
        "activity": "W",
    }

    rows = create_window_rows([manifest_row], tmp_path, window_seconds=1.0)

    assert len(rows) == 2
    assert {row["recording_group_id"] for row in rows} == {
        manifest_row["recording_group_id"]
    }
    assert all("split" not in row for row in rows)
    assert rows[0]["window_id"].endswith("rx=1|window=0000")
