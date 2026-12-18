import pytest

from src.analysis.analyze_ehunam_window_quality import (
    concentration_summary,
    create_summary_rows,
    quality_summary,
)


def _row(split: str, activity: str, frames: int, duration: float) -> dict[str, str]:
    return {
        "window_id": f"{split}-{activity}-{frames}",
        "split": split,
        "activity": activity,
        "frame_count": str(frames),
        "observed_duration_seconds": str(duration),
        "median_delta_t_ms": "1.0",
        "max_delta_t_ms": "10.0",
    }


def test_quality_summary_counts_low_density_windows() -> None:
    rows = [
        _row("train", "W", 2, 0.1),
        _row("train", "W", 98, 0.9),
        _row("train", "W", 1000, 0.999),
    ]

    summary = quality_summary(rows, "train", "W")

    assert summary["window_count"] == 3
    assert summary["frame_count_median"] == 98
    assert summary["windows_below_100_frames"] == 2
    assert summary["percent_below_100_frames"] == pytest.approx(200 / 3)


def test_summary_rows_include_overall_and_available_groups() -> None:
    rows = [
        _row("train", "W", 900, 0.99),
        _row("validation", "S", 1000, 0.999),
    ]

    summaries = create_summary_rows(rows)

    keys = {(row["split"], row["activity"]) for row in summaries}
    assert keys == {
        ("ALL", "ALL"),
        ("train", "ALL"),
        ("train", "W"),
        ("validation", "ALL"),
        ("validation", "S"),
    }


def test_concentration_summary_reports_group_specific_rates() -> None:
    rows = [
        {**_row("train", "W", 50, 0.9), "receiver": "1"},
        {**_row("train", "W", 500, 0.99), "receiver": "1"},
        {**_row("train", "W", 1000, 0.999), "receiver": "2"},
    ]

    summaries = concentration_summary(rows, ("receiver",), threshold=100)

    by_receiver = {row["group_value"]: row for row in summaries}
    assert by_receiver["1"]["low_frame_window_count"] == 1
    assert by_receiver["1"]["low_frame_window_percent"] == 50.0
    assert by_receiver["2"]["low_frame_window_percent"] == 0.0
