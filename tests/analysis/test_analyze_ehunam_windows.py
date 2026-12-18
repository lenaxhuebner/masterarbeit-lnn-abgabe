import numpy as np
import pytest

from src.analysis.analyze_ehunam_windows import (
    aggregate_for_display,
    centered_window_mask,
    select_recordings,
)


def test_centered_window_uses_elapsed_time_instead_of_frame_count() -> None:
    times = np.array([0.0, 0.1, 0.4, 0.9, 1.0])

    mask = centered_window_mask(times, duration_seconds=0.6, center_seconds=0.5)

    np.testing.assert_array_equal(mask, [False, False, True, False, False])


def test_display_aggregation_uses_every_frame() -> None:
    times = np.arange(6, dtype=np.float64)
    values = np.arange(6, dtype=np.float64).reshape(-1, 1)

    centers, image = aggregate_for_display(times, values, max_columns=2)

    np.testing.assert_allclose(centers, [1.25, 3.75])
    np.testing.assert_allclose(image, [[1.0, 4.0]])


def test_recording_selection_is_deterministic_per_activity() -> None:
    rows = []
    for activity in ("W", "S", "J", "T", "G", "F"):
        rows.extend(
            [
                {
                    "split": "train",
                    "activity": activity,
                    "receiver": "1",
                    "relative_path": f"z_{activity}.mat",
                },
                {
                    "split": "train",
                    "activity": activity,
                    "receiver": "1",
                    "relative_path": f"a_{activity}.mat",
                },
            ]
        )

    selected = select_recordings(rows, split="train", receiver=1)

    assert [row["relative_path"] for row in selected] == [
        f"a_{activity}.mat" for activity in ("W", "S", "J", "T", "G", "F")
    ]

    representative = select_recordings(
        rows, split="train", receiver=1, activities=("S", "W", "F")
    )
    assert [row["activity"] for row in representative] == ["S", "W", "F"]


def test_centered_window_rejects_non_positive_duration() -> None:
    with pytest.raises(ValueError, match="positive"):
        centered_window_mask(np.array([0.0]), 0.0, 0.0)
