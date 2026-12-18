import csv
from pathlib import Path

import numpy as np

from src.data.ehunam.normalization import (
    compute_training_statistics,
    create_loso_normalizations,
    merge_frame_spans,
    normalization_path_for_manifest,
    save_normalization,
)
from src.data.ehunam.preprocessing import (
    processed_phase_lrt_path,
    processed_recording_paths,
)


FIELDS = [
    "window_id",
    "relative_path",
    "recording_group_id",
    "receiver",
    "subject",
    "activity",
    "split",
    "valid_frame_start",
    "valid_frame_stop",
    "frame_count",
    "observed_duration_seconds",
]


def _row(path: str, split: str, start: int, stop: int) -> dict[str, object]:
    return {
        "window_id": f"{path}-{start}",
        "relative_path": path,
        "recording_group_id": f"group-{path}",
        "receiver": "1",
        "subject": "a" if split == "train" else "f",
        "activity": "W",
        "split": split,
        "valid_frame_start": start,
        "valid_frame_stop": stop,
        "frame_count": stop - start,
        "observed_duration_seconds": 1.0,
    }


def test_merge_frame_spans_avoids_overlap_double_counting() -> None:
    assert merge_frame_spans([(3, 5), (0, 2), (2, 4), (8, 9)]) == [(0, 5), (8, 9)]


def test_statistics_use_training_windows_only(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    train_path = "irregular/train.mat"
    validation_path = "irregular/validation.mat"
    for relative_path, values in (
        (train_path, np.array([[1.0] * 241, [3.0] * 241], dtype=np.float32)),
        (validation_path, np.array([[1000.0] * 241], dtype=np.float32)),
    ):
        amplitudes_path, times_path = processed_recording_paths(
            relative_path, processed_root
        )
        amplitudes_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(amplitudes_path, values)
        np.save(times_path, np.arange(values.shape[0], dtype=np.float64))

    manifest = tmp_path / "windows.csv"
    rows = [
        _row(train_path, "train", 0, 2),
        _row(validation_path, "validation", 0, 1),
        _row(validation_path, "test", 0, 1),
    ]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    mean, std, frame_count, window_count = compute_training_statistics(
        manifest, processed_root, chunk_frames=1
    )

    np.testing.assert_allclose(mean, 2.0)
    np.testing.assert_allclose(std, 1.0)
    assert frame_count == 2
    assert window_count == 1


def test_combined_statistics_include_amplitude_and_lrt_phase(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    relative_path = "irregular/train.mat"
    amplitudes_path, times_path = processed_recording_paths(
        relative_path, processed_root
    )
    phase_path = processed_phase_lrt_path(relative_path, processed_root)
    amplitudes_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(amplitudes_path, np.array([[1.0] * 241, [3.0] * 241], dtype=np.float32))
    np.save(phase_path, np.array([[-2.0] * 241, [2.0] * 241], dtype=np.float32))
    np.save(times_path, np.arange(2, dtype=np.float64))

    manifest = tmp_path / "windows.csv"
    rows = [
        _row(relative_path, "train", 0, 2),
        _row(relative_path, "validation", 0, 1),
        _row(relative_path, "test", 1, 2),
    ]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    mean, std, frame_count, _ = compute_training_statistics(
        manifest,
        processed_root,
        feature_representation="amplitude_phase_lrt",
    )

    assert mean.shape == (482,)
    np.testing.assert_allclose(mean[:241], 2.0)
    np.testing.assert_allclose(mean[241:], 0.0)
    np.testing.assert_allclose(std[:241], 1.0)
    np.testing.assert_allclose(std[241:], 2.0)
    assert frame_count == 2


def test_save_normalization_uses_float32_feature_vectors(tmp_path: Path) -> None:
    output = save_normalization(
        np.arange(241, dtype=np.float64),
        np.ones(241, dtype=np.float64),
        frame_count=100,
        window_count=10,
        output_path=tmp_path / "stats.npz",
    )

    with np.load(output) as stats:
        assert stats["mean"].shape == (241,)
        assert stats["mean"].dtype == np.float32
        assert stats["standard_deviation"].dtype == np.float32


def test_outer_loso_fold_has_its_own_normalization_path() -> None:
    path = normalization_path_for_manifest(
        "data/manifests/ehunam/loso/fold_test_c.csv"
    )

    assert path.as_posix().endswith(
        "normalization/loso/fold_test_c_train_subcarrier_standardization.npz"
    )

    combined_path = normalization_path_for_manifest(
        "data/manifests/ehunam/loso/fold_test_c.csv",
        "amplitude_phase_lrt",
    )
    assert combined_path.as_posix().endswith(
        "normalization/loso/"
        "fold_test_c_train_amplitude_phase_lrt_standardization.npz"
    )


def test_create_loso_normalizations_uses_fold_training_rows(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    manifest_dir = tmp_path / "loso"
    output_dir = tmp_path / "normalization"
    manifest_dir.mkdir()
    relative_paths = {
        "train": "irregular/train.mat",
        "validation": "irregular/validation.mat",
        "test": "irregular/test.mat",
    }
    rows = []
    for split, relative_path in relative_paths.items():
        amplitudes_path, times_path = processed_recording_paths(
            relative_path, processed_root
        )
        amplitudes_path.parent.mkdir(parents=True, exist_ok=True)
        value = {"train": 2.0, "validation": 100.0, "test": 1000.0}[split]
        np.save(amplitudes_path, np.full((2, 241), value, dtype=np.float32))
        np.save(times_path, np.arange(2, dtype=np.float64))
        rows.append(_row(relative_path, split, 0, 2))

    manifest = manifest_dir / "fold_test_a.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    outputs = create_loso_normalizations(
        manifest_dir, processed_root, output_dir
    )

    with np.load(outputs["a"]) as statistics:
        np.testing.assert_allclose(statistics["mean"], 2.0)
