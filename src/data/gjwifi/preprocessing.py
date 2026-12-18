"""Convert compressed GJWiFi CSV recordings into random-access NumPy shards."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

from src.data.manifest_io import write_manifest_rows


DEFAULT_RAW_ROOT = Path("data/raw/gjwifi")
DEFAULT_PROCESSED_ROOT = Path("data/processed/gjwifi/log_amplitude")
DEFAULT_MANIFEST_PATH = Path("data/manifests/gjwifi/recordings.csv")
SUBCARRIER_COUNT = 30
RECEIVER_COUNT = 3
TRANSMITTER_COUNT = 1
INPUT_SIZE = RECEIVER_COUNT * SUBCARRIER_COUNT
TIMESTAMP_SCALE_SECONDS = 1e-6
TIMESTAMP_MODULUS = 2**32
BFEE_COUNT_MODULUS = 2**16
NOMINAL_PACKET_RATE_HZ = 320.0
FEATURE_LAYOUT = "log1p(abs(csi))[rx1_sc1..30,rx2_sc1..30,rx3_sc1..30]"
FILENAME_PATTERN = re.compile(
    r"^E(?P<environment>\d+)_S(?P<subject>\d+)_C(?P<condition>\d+)_"
    r"A(?P<activity>\d+)_T(?P<trial>\d+)\.csv$"
)
MANIFEST_FIELDS = (
    "recording_id",
    "environment",
    "subject",
    "condition",
    "activity",
    "trial",
    "label",
    "source_archive_relative_path",
    "source_member",
    "signals_relative_path",
    "times_relative_path",
    "frame_start",
    "frame_stop",
    "frame_count",
    "duration_seconds",
    "mean_interval_seconds",
    "max_interval_seconds",
    "invalid_rows_dropped",
    "timestamp_wraps",
    "non_increasing_timestamps_dropped",
    "timestamp_source",
    "timestamp_reconstructed",
)


class InvalidRecordingError(ValueError):
    """Raised when a published recording has too few usable packets."""


def subject_environment(subject: int) -> int:
    """Return the published environment containing a subject."""
    if not 1 <= subject <= 30:
        raise ValueError("subject must be between 1 and 30")
    return (subject - 1) // 10 + 1


def subject_archive(raw_root: str | Path, subject: int) -> Path:
    environment = subject_environment(subject)
    return Path(raw_root) / f"environment_{environment}" / f"Subject {subject}.zip"


def subject_cache_paths(
    processed_root: str | Path, subject: int
) -> tuple[Path, Path, Path]:
    root = Path(processed_root)
    return (
        root / f"subject_{subject:02d}_signals.npy",
        root / f"subject_{subject:02d}_times.npy",
        root / f"subject_{subject:02d}_recordings.csv",
    )


def _parse_complex(value: str) -> complex:
    return complex(value.replace("+-", "-").replace("i", "j"))


def _member_metadata(member: str) -> dict[str, int]:
    name = Path(member).name
    match = FILENAME_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected GJWiFi CSV filename: {member}")
    return {key: int(value) for key, value in match.groupdict().items()}


def _read_header(payload: bytes, member: str) -> list[str]:
    first_line = payload.splitlines()[0].decode("utf-8-sig")
    header = next(csv.reader([first_line]))
    expected_csi = [
        f"csi_1_{receiver}_{subcarrier}"
        for receiver in range(1, RECEIVER_COUNT + 1)
        for subcarrier in range(1, SUBCARRIER_COUNT + 1)
    ]
    if header[:13] != [
        "timestamp_low", "bfee_count", "Nrx", "Ntx", "rssi_a", "rssi_b",
        "rssi_c", "noise", "agc", "perm_1", "perm_2", "perm_3", "rate",
    ] or header[13:] != expected_csi:
        raise ValueError(f"Unexpected GJWiFi columns in {member}")
    return header


def _unwrap_and_filter_timestamps(
    timestamps: np.ndarray, *, modulus: int = TIMESTAMP_MODULUS,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Unwrap the uint32 clock and reject duplicate/backward packets."""
    raw = np.asarray(timestamps, dtype=np.int64).reshape(-1)
    unwrapped = np.empty(raw.size, dtype=np.int64)
    keep = np.ones(raw.size, dtype=bool)
    offset = 0
    wraps = 0
    previous: int | None = None
    for index, value in enumerate(raw):
        candidate = int(value) + offset
        if previous is not None and candidate <= previous:
            if int(value) < int(raw[index - 1]) and previous - candidate > modulus // 2:
                offset += modulus
                wraps += 1
                candidate = int(value) + offset
            if candidate <= previous:
                keep[index] = False
                continue
        unwrapped[index] = candidate
        previous = candidate
    return unwrapped[keep], keep, wraps, int((~keep).sum())


def load_recording(payload: bytes, member: str) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Parse and clean one CSV member without extracting it to disk."""
    _read_header(payload, member)
    metadata = np.loadtxt(
        io.BytesIO(payload), delimiter=",", skiprows=1, usecols=(0, 1, 2, 3),
        dtype=np.float64, ndmin=2,
    )
    csi = np.loadtxt(
        io.BytesIO(payload), delimiter=",", skiprows=1, usecols=range(13, 103),
        dtype=np.complex64, converters=_parse_complex, ndmin=2, encoding="utf-8",
    )
    if metadata.shape[0] != csi.shape[0] or csi.shape[1] != INPUT_SIZE:
        raise ValueError(f"Inconsistent rows or CSI shape in {member}")
    finite_measurement = np.all(np.isfinite(metadata[:, 1:]), axis=1) & np.all(
        np.isfinite(csi), axis=1
    )
    timestamp_in_uint32_range = (metadata[:, 0] >= 0) & (
        metadata[:, 0] < TIMESTAMP_MODULUS
    )
    expected_shape = (metadata[:, 2] == RECEIVER_COUNT) & (
        metadata[:, 3] == TRANSMITTER_COUNT
    )
    base_valid = finite_measurement & expected_shape
    timestamp_valid = np.isfinite(metadata[:, 0]) & timestamp_in_uint32_range
    usable_timestamp_fraction = float(timestamp_valid[base_valid].mean()) if np.any(base_valid) else 0.0
    if usable_timestamp_fraction >= 0.9:
        valid = base_valid & timestamp_valid
        timestamps, timestamp_keep, wraps, non_increasing = _unwrap_and_filter_timestamps(
            metadata[valid, 0].astype(np.int64)
        )
        relative_times = (
            timestamps - timestamps[0]
        ).astype(np.float64) * TIMESTAMP_SCALE_SECONDS
        timestamp_source = "timestamp_low"
    else:
        counter_valid = (metadata[:, 1] >= 0) & (metadata[:, 1] < BFEE_COUNT_MODULUS)
        valid = base_valid & counter_valid
        packet_counts, timestamp_keep, wraps, non_increasing = _unwrap_and_filter_timestamps(
            metadata[valid, 1].astype(np.int64), modulus=BFEE_COUNT_MODULUS
        )
        relative_times = (
            packet_counts - packet_counts[0]
        ).astype(np.float64) / NOMINAL_PACKET_RATE_HZ
        timestamp_source = "bfee_count_320hz_reconstruction"
    invalid_rows = int((~valid).sum())
    csi = csi[valid][timestamp_keep]
    if relative_times.size < 2:
        raise InvalidRecordingError(
            f"Fewer than two valid packets in {member} "
            f"({invalid_rows}/{len(valid)} rows rejected)"
        )
    features = np.log1p(np.abs(csi)).astype(np.float32)
    if not np.all(np.isfinite(features)) or np.any(np.diff(relative_times) <= 0):
        raise ValueError(f"Cleaning failed for {member}")
    quality = {
        "invalid_rows_dropped": invalid_rows,
        "timestamp_wraps": wraps,
        "non_increasing_timestamps_dropped": non_increasing,
        "timestamp_source": timestamp_source,
        "timestamp_reconstructed": int(timestamp_source != "timestamp_low"),
    }
    return features, relative_times.astype(np.float32), quality


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.setdefault("timestamp_source", "timestamp_low")
        row.setdefault("timestamp_reconstructed", "0")
    return rows


def _validate_cache(
    signals_path: Path, times_path: Path, manifest_path: Path
) -> list[dict[str, str]]:
    rows = _read_rows(manifest_path)
    if not rows:
        raise ValueError(f"Empty GJWiFi subject manifest: {manifest_path}")
    signals = np.load(signals_path, mmap_mode="r", allow_pickle=False)
    times = np.load(times_path, mmap_mode="r", allow_pickle=False)
    used_frames = int(rows[-1]["frame_stop"])
    if (
        signals.ndim != 2 or signals.shape[1] != INPUT_SIZE
        or signals.shape[0] < used_frames or signals.dtype != np.float16
    ):
        raise ValueError(f"Invalid GJWiFi signal cache: {signals_path}")
    if times.ndim != 1 or times.shape[0] < used_frames or times.dtype != np.float32:
        raise ValueError(f"Invalid GJWiFi time cache: {times_path}")
    return rows


def prepare_subject(
    subject: int,
    *,
    raw_root: str | Path = DEFAULT_RAW_ROOT,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    overwrite: bool = False,
    reserve_gib: float = 1.0,
) -> list[dict[str, object]]:
    """Prepare one compressed subject archive as two memory-mapped shards."""
    archive = subject_archive(raw_root, subject)
    signals_path, times_path, subject_manifest = subject_cache_paths(
        processed_root, subject
    )
    if (
        not overwrite and signals_path.exists() and times_path.exists()
        and subject_manifest.exists()
    ):
        cached_rows = [
            dict(row) for row in _validate_cache(signals_path, times_path, subject_manifest)
        ]
        metadata_path = subject_manifest.with_suffix(".json")
        if not metadata_path.exists():
            metadata_path.write_text(
                json.dumps(
                    {
                        "subject": subject,
                        "archive_recording_count": len(cached_rows),
                        "valid_recording_count": len(cached_rows),
                        "skipped_recordings": [],
                    }, indent=2,
                ), encoding="utf-8",
            )
        return cached_rows
    if not archive.exists():
        raise FileNotFoundError(archive)

    environment = subject_environment(subject)
    with zipfile.ZipFile(archive) as source:
        members = sorted(
            (name for name in source.namelist() if name.lower().endswith(".csv")),
            key=lambda name: tuple(_member_metadata(name).values()),
        )
        if not members:
            raise ValueError(f"No CSV recordings in {archive}")
        for member in members:
            values = _member_metadata(member)
            if values["environment"] != environment or values["subject"] != subject:
                raise ValueError(f"Filename metadata does not match {archive}: {member}")
        # Counting line endings is exact for the published files and avoids parsing twice.
        payloads: list[tuple[str, bytes]] = []
        frame_capacity = 0
        for member in members:
            payload = source.read(member)
            payloads.append((member, payload))
            line_breaks = payload.count(b"\n")
            frame_capacity += max(
                0, line_breaks - 1 + int(not payload.endswith((b"\n", b"\r")))
            )

    required = frame_capacity * (
        INPUT_SIZE * np.dtype(np.float16).itemsize + np.dtype(np.float32).itemsize
    )
    processed_root = Path(processed_root)
    processed_root.mkdir(parents=True, exist_ok=True)
    if required + int(reserve_gib * 1024**3) > shutil.disk_usage(processed_root).free:
        raise OSError(f"Insufficient disk space to prepare subject {subject}")

    signal_tmp = signals_path.with_suffix(".npy.tmp")
    time_tmp = times_path.with_suffix(".npy.tmp")
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    try:
        signal_output = np.lib.format.open_memmap(
            signal_tmp, mode="w+", dtype=np.float16,
            shape=(frame_capacity, INPUT_SIZE),
        )
        time_output = np.lib.format.open_memmap(
            time_tmp, mode="w+", dtype=np.float32, shape=(frame_capacity,)
        )
        cursor = 0
        for member, payload in payloads:
            values = _member_metadata(member)
            try:
                features, times, quality = load_recording(payload, member)
            except InvalidRecordingError as error:
                skipped.append({"source_member": member, "reason": str(error)})
                print(f"GJWiFi: skipping invalid recording: {error}", flush=True)
                continue
            stop = cursor + len(times)
            signal_output[cursor:stop] = features.astype(np.float16)
            time_output[cursor:stop] = times
            delta = np.diff(times.astype(np.float64))
            recording_id = Path(member).stem
            rows.append(
                {
                    "recording_id": recording_id,
                    **values,
                    "label": values["activity"] - 1,
                    "source_archive_relative_path": archive.relative_to(Path(raw_root)).as_posix(),
                    "source_member": member,
                    "signals_relative_path": signals_path.name,
                    "times_relative_path": times_path.name,
                    "frame_start": cursor,
                    "frame_stop": stop,
                    "frame_count": len(times),
                    "duration_seconds": float(times[-1]),
                    "mean_interval_seconds": float(delta.mean()),
                    "max_interval_seconds": float(delta.max()),
                    **quality,
                }
            )
            cursor = stop
        signal_output.flush(); time_output.flush()
        del signal_output, time_output
        signal_tmp.replace(signals_path); time_tmp.replace(times_path)
        write_manifest_rows(subject_manifest, rows, fieldnames=MANIFEST_FIELDS)
        subject_manifest.with_suffix(".json").write_text(
            json.dumps(
                {
                    "subject": subject,
                    "archive_recording_count": len(members),
                    "valid_recording_count": len(rows),
                    "skipped_recordings": skipped,
                }, indent=2,
            ), encoding="utf-8",
        )
    finally:
        for temporary in (signal_tmp, time_tmp):
            if temporary.exists():
                temporary.unlink()
    _validate_cache(signals_path, times_path, subject_manifest)
    return rows


def prepare_dataset(
    subjects: tuple[int, ...] = tuple(range(1, 31)),
    *, raw_root: str | Path = DEFAULT_RAW_ROOT,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    overwrite: bool = False,
) -> Path:
    all_rows: list[dict[str, object]] = []
    skipped_recordings: list[dict[str, object]] = []
    for position, subject in enumerate(subjects, 1):
        rows = prepare_subject(
            subject, raw_root=raw_root, processed_root=processed_root,
            overwrite=overwrite,
        )
        all_rows.extend(rows)
        subject_metadata_path = subject_cache_paths(processed_root, subject)[2].with_suffix(".json")
        if subject_metadata_path.exists():
            subject_metadata = json.loads(subject_metadata_path.read_text(encoding="utf-8"))
            skipped_recordings.extend(
                {"subject": subject, **item}
                for item in subject_metadata.get("skipped_recordings", [])
            )
        print(f"GJWiFi preprocessing: {position}/{len(subjects)} subjects "
              f"(subject {subject}, {len(rows)} recordings)", flush=True)
    output = Path(manifest_path)
    write_manifest_rows(output, all_rows, fieldnames=MANIFEST_FIELDS)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "subjects": list(subjects), "recording_count": len(all_rows),
                "frame_count": sum(int(row["frame_count"]) for row in all_rows),
                "environment_count": 3, "activity_count": 12,
                "subcarrier_count": SUBCARRIER_COUNT,
                "receiver_count": RECEIVER_COUNT,
                "transmitter_count": TRANSMITTER_COUNT,
                "input_size": INPUT_SIZE, "feature_layout": FEATURE_LAYOUT,
                "signal_storage_dtype": "float16", "model_dtype": "float32",
                "time_storage_dtype": "float32", "temporal_interpolation": False,
                "timestamp_unit": "seconds", "raw_timestamp_unit": "microseconds",
                "invalid_rows_dropped": sum(int(row["invalid_rows_dropped"]) for row in all_rows),
                "timestamp_wraps": sum(int(row["timestamp_wraps"]) for row in all_rows),
                "non_increasing_timestamps_dropped": sum(
                    int(row["non_increasing_timestamps_dropped"]) for row in all_rows
                ),
                "timestamp_reconstructed_recording_count": sum(
                    int(row["timestamp_reconstructed"]) for row in all_rows
                ),
                "timestamp_reconstruction": (
                    "invalid timestamp_low recordings use unwrapped bfee_count / 320 Hz"
                ),
                "skipped_recording_count": len(skipped_recordings),
                "skipped_recordings": skipped_recordings,
            }, indent=2,
        ), encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 31)))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    subjects = tuple(args.subjects)
    if len(set(subjects)) != len(subjects) or any(not 1 <= item <= 30 for item in subjects):
        parser.error("--subjects must contain unique values from 1 to 30")
    output = prepare_dataset(
        subjects, raw_root=args.raw_root, processed_root=args.processed_root,
        manifest_path=args.manifest, overwrite=args.overwrite,
    )
    print(f"Saved GJWiFi recording manifest to: {output}")


if __name__ == "__main__":
    main()
