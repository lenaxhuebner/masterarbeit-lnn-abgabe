import csv
from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.data.ehunam.manifest import (
    create_manifest,
    inspect_recording,
    recording_group_id,
    select_training_candidates,
)


def _write_recording(path: Path, receiver: int, activity: str = "J") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        path,
        {
            "TimeStamp": [[0.0], [0.1], [-1.0], [0.3]],
            "Activity": activity,
            "People": "a",
            "Rx": receiver,
            "BW": 20,
            "Subcarriers": 64,
            # Eine grosse CSI-Variable stellt sicher, dass das Manifest sie
            # weder benoetigt noch inhaltlich auswertet.
            "CSI": np.ones((4, 64), dtype=np.complex128),
        },
    )


def test_recording_group_id_ignores_receiver() -> None:
    first = Path("irregular/MC1_01B_1_HAR_a_J_#_#_01.mat")
    second = Path("irregular/MC1_01B_4_HAR_a_J_#_#_01.mat")

    assert recording_group_id(first) == recording_group_id(second)


def test_inspect_recording_reports_timestamp_quality(tmp_path: Path) -> None:
    root = tmp_path / "ehunam"
    path = root / "regular" / "MC1_01A_1_HAR_a_J_#_#_01.mat"
    _write_recording(path, receiver=1)

    row = inspect_recording(path, root)

    assert row["frame_count"] == 4
    assert row["valid_frame_count"] == 3
    assert row["invalid_timestamp_count"] == 1
    assert row["active_subcarrier_count"] == 56
    assert row["duration_seconds"] == 0.3
    assert row["median_delta_t_ms"] == 150.0


def test_create_manifest_groups_receivers_and_writes_csv(tmp_path: Path) -> None:
    root = tmp_path / "ehunam"
    for receiver in (1, 2):
        _write_recording(
            root / "regular" / f"MC1_01A_{receiver}_HAR_a_J_#_#_01.mat",
            receiver,
        )
    output = tmp_path / "manifest.csv"

    rows = create_manifest(root, output)

    assert len(rows) == 2
    assert rows[0]["recording_group_id"] == rows[1]["recording_group_id"]
    with output.open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 2


def test_training_selection_excludes_composite_and_regular_recordings() -> None:
    rows = [
        {"sampling": "irregular", "set": "05", "activity": "W", "is_multilabel": False},
        {"sampling": "irregular", "set": "05", "activity": "WG", "is_multilabel": True},
        {"sampling": "irregular", "set": "05", "activity": "E", "is_multilabel": False},
        {"sampling": "regular", "set": "05", "activity": "W", "is_multilabel": False},
        {"sampling": "irregular", "set": "03", "activity": "W", "is_multilabel": False},
    ]
    selected = select_training_candidates(rows)

    assert selected == [rows[0]]
