import csv
import io
from pathlib import Path

import numpy as np

from src.data.gjwifi.dataset import GJWiFiDataset, packet_keep_indices
from src.data.gjwifi.paper_preprocessing import hampel_filter, six_class_label
from src.data.gjwifi.preprocessing import INPUT_SIZE, load_recording
from src.data.gjwifi.splitting import assign_fold, assign_train_validation
from src.data.gjwifi.windowing import create_time_windows


def _csv_payload(timestamps: list[str], counters: list[int]) -> bytes:
    header = [
        "timestamp_low", "bfee_count", "Nrx", "Ntx", "rssi_a", "rssi_b",
        "rssi_c", "noise", "agc", "perm_1", "perm_2", "perm_3", "rate",
    ] + [
        f"csi_1_{receiver}_{subcarrier}"
        for receiver in range(1, 4)
        for subcarrier in range(1, 31)
    ]
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    for timestamp, counter in zip(timestamps, counters):
        writer.writerow(
            [timestamp, counter, 3, 1, 40, 39, 38, -127, 36, 1, 2, 3, 256]
            + ["3+4i"] * INPUT_SIZE
        )
    return output.getvalue().encode()


def test_load_recording_preserves_valid_timestamps():
    payload = _csv_payload(["1000", "4125", "7250"], [10, 11, 12])
    features, times, quality = load_recording(payload, "E1_S01_C01_A01_T01.csv")
    assert features.shape == (3, 90)
    np.testing.assert_allclose(features, np.log1p(5.0))
    np.testing.assert_allclose(times, [0.0, 0.003125, 0.00625])
    assert quality["timestamp_source"] == "timestamp_low"


def test_load_recording_repairs_exported_unsigned_negative_timestamps():
    broken = ["1.84467440735417e+19"] * 3
    payload = _csv_payload(broken, [10, 11, 13])
    _, times, quality = load_recording(payload, "E1_S01_C01_A01_T01.csv")
    np.testing.assert_allclose(times, [0.0, 1 / 320, 3 / 320])
    assert quality["timestamp_reconstructed"] == 1
    assert quality["timestamp_source"] == "bfee_count_320hz_reconstruction"


def test_windows_stay_within_the_recording_duration():
    times = np.arange(0.0, 4.001, 0.01)
    windows = create_time_windows(times, window_seconds=2.0, stride_seconds=1.0)
    assert [window["window_start_seconds"] for window in windows] == [0.0, 1.0, 2.0]
    assert all(window["frame_count"] == 200 for window in windows)


def test_loso_split_keeps_all_windows_of_a_recording_together():
    rows = []
    for subject in (1, 2, 3):
        for label in (0, 1):
            for recording in range(5):
                for window in range(2):
                    rows.append(
                        {
                            "subject": str(subject), "label": str(label),
                            "recording_id": f"s{subject}-a{label}-r{recording}",
                            "window_id": f"s{subject}-a{label}-r{recording}-w{window}",
                        }
                    )
    assigned = assign_fold(rows, 1, validation_fraction=0.2, seed=42)
    assert {row["split"] for row in assigned if row["subject"] == "1"} == {"test"}
    by_recording = {}
    for row in assigned:
        by_recording.setdefault(row["recording_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_recording.values())


def test_train_validation_split_includes_every_subject_without_recording_leakage():
    rows = []
    for subject in (1, 2, 3):
        for label in (0, 1):
            for recording in range(5):
                for window in range(2):
                    rows.append(
                        {
                            "subject": str(subject), "label": str(label),
                            "recording_id": f"s{subject}-a{label}-r{recording}",
                            "window_id": f"s{subject}-a{label}-r{recording}-w{window}",
                        }
                    )
    assigned = assign_train_validation(rows, validation_fraction=0.2, seed=42)
    assert {row["split"] for row in assigned} == {"train", "validation"}
    for subject in (1, 2, 3):
        assert {row["split"] for row in assigned if row["subject"] == str(subject)} == {
            "train", "validation",
        }
    by_recording = {}
    for row in assigned:
        by_recording.setdefault(row["recording_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_recording.values())


def test_packet_loss_is_reproducible_and_preserves_time_endpoints():
    first = packet_keep_indices(100, 0.3, sample_id="sample", seed=7)
    second = packet_keep_indices(100, 0.3, sample_id="sample", seed=7)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 70
    assert first[0] == 0 and first[-1] == 99
    burst = packet_keep_indices(
        100, 0.3, sample_id="sample", seed=7, model="burst", burst_length=5
    )
    assert len(burst) == 70
    assert burst[0] == 0 and burst[-1] == 99
    mixed = packet_keep_indices(
        100, 0.3, sample_id="sample", seed=7, model="mixed", burst_length=5
    )
    np.testing.assert_array_equal(
        mixed,
        packet_keep_indices(
            100, 0.3, sample_id="sample", seed=7, model="mixed", burst_length=5
        ),
    )
    assert len(mixed) == 70


def test_paper_labels_consolidate_twelve_segments_into_six_classes():
    assert [six_class_label(activity) for activity in range(1, 13)] == [
        0, 1, 0, 0, 1, 2, 3, 2, 3, 4, 4, 5,
    ]


def test_hampel_filter_replaces_temporal_spike_only():
    values = np.ones((41, INPUT_SIZE), dtype=np.float32)
    values[20, 4] = 100.0
    filtered, replaced = hampel_filter(values, half_window=3, sigma=3.0)
    assert replaced == 1
    assert filtered[20, 4] == 1.0
    np.testing.assert_array_equal(filtered[:, 5], values[:, 5])


def test_recording_minmax_uses_all_windows_of_the_recording(tmp_path: Path):
    processed = tmp_path / "processed"
    processed.mkdir()
    signals = np.tile(np.arange(6, dtype=np.float32)[:, None], (1, INPUT_SIZE))
    np.save(processed / "signals.npy", signals)
    np.save(processed / "times.npy", np.arange(6, dtype=np.float32))
    manifest = tmp_path / "windows.csv"
    fields = (
        "window_id", "recording_id", "subject", "environment", "condition",
        "label", "split", "signals_relative_path", "times_relative_path",
        "frame_start", "frame_stop", "frame_count",
    )
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for window_id, start, stop in (("w0", 0, 4), ("w1", 2, 6)):
            writer.writerow(
                {
                    "window_id": window_id, "recording_id": "recording",
                    "subject": 1, "environment": 1, "condition": 1,
                    "label": 0, "split": "train",
                    "signals_relative_path": "signals.npy",
                    "times_relative_path": "times.npy",
                    "frame_start": start, "frame_stop": stop,
                    "frame_count": stop - start,
                }
            )

    dataset = GJWiFiDataset(
        manifest,
        processed_root=processed,
        normalization_mode="recording_minmax",
    )

    np.testing.assert_allclose(
        dataset[0]["signals"][:, 0].numpy(),
        [0.0, 0.2, 0.4, 0.6],
    )
    np.testing.assert_allclose(
        dataset[1]["signals"][:, 0].numpy(),
        [0.4, 0.6, 0.8, 1.0],
    )

    window_dataset = GJWiFiDataset(
        manifest,
        processed_root=processed,
        normalization_mode="window_minmax",
    )
    np.testing.assert_allclose(
        window_dataset[0]["signals"][:, 0].numpy(),
        [0.0, 1 / 3, 2 / 3, 1.0],
    )
    np.testing.assert_allclose(
        window_dataset[1]["signals"][:, 0].numpy(),
        [0.0, 1 / 3, 2 / 3, 1.0],
    )


def test_compressed_packet_loss_time_removes_gaps_without_changing_signals(
    tmp_path: Path,
):
    processed = tmp_path / "processed"
    processed.mkdir()
    signals = np.tile(np.arange(4, dtype=np.float32)[:, None], (1, INPUT_SIZE))
    np.save(processed / "signals.npy", signals)
    np.save(processed / "times.npy", np.arange(4, dtype=np.float32))
    manifest = tmp_path / "windows.csv"
    fields = (
        "window_id", "recording_id", "subject", "environment", "condition",
        "label", "split", "signals_relative_path", "times_relative_path",
        "frame_start", "frame_stop", "frame_count",
    )
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "w0", "recording_id": "recording",
                "subject": 1, "environment": 1, "condition": 1,
                "label": 0, "split": "test",
                "signals_relative_path": "signals.npy",
                "times_relative_path": "times.npy",
                "frame_start": 0, "frame_stop": 4, "frame_count": 4,
            }
        )

    common = {
        "processed_root": processed,
        "normalization_mode": "recording_minmax",
        "packet_loss_rate": {"test": 0.25},
        "packet_loss_seed": 7,
    }
    preserved = GJWiFiDataset(manifest, **common)[0]
    compressed = GJWiFiDataset(
        manifest, packet_loss_time_mode="compressed", **common
    )[0]

    np.testing.assert_allclose(
        preserved["signals"].numpy(), compressed["signals"].numpy()
    )
    np.testing.assert_allclose(compressed["delta_times"].numpy(), [0.0, 1.0, 1.0])
    assert float(preserved["delta_times"].sum()) == 3.0
    assert float(compressed["delta_times"].sum()) == 2.0

    augmented = GJWiFiDataset(
        manifest,
        processed_root=processed,
        normalization_mode="recording_minmax",
        packet_loss_rate=0.25,
        packet_loss_seed=7,
        packet_loss_resample_each_epoch=True,
    )
    augmented.rows[0]["split"] = "train"
    augmented.set_epoch(0)
    first_mask = augmented[0]["signals"].numpy()
    augmented.set_epoch(3)
    later_mask = augmented[0]["signals"].numpy()
    augmented.set_epoch(0)
    repeated_mask = augmented[0]["signals"].numpy()
    np.testing.assert_array_equal(first_mask, repeated_mask)
    assert not np.array_equal(first_mask, later_mask)
