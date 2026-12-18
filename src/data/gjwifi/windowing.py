"""Create time-based GJWiFi windows without crossing recording boundaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .preprocessing import (
    DEFAULT_MANIFEST_PATH as DEFAULT_RECORDING_MANIFEST,
    DEFAULT_PROCESSED_ROOT,
    MANIFEST_FIELDS as RECORDING_FIELDS,
)


DEFAULT_OUTPUT_PATH = Path("data/manifests/gjwifi/windows_2s_stride_1s.csv")
DEFAULT_WINDOW_SECONDS = 2.0
DEFAULT_STRIDE_SECONDS = 1.0
WINDOW_FIELDS = RECORDING_FIELDS + (
    "window_id", "window_index", "window_start_seconds", "window_end_seconds",
    "first_frame_time_seconds", "last_frame_time_seconds",
    "observed_duration_seconds", "median_delta_t_ms", "window_max_interval_seconds",
)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty GJWiFi manifest: {path}")
    return rows


def create_time_windows(
    relative_times: np.ndarray,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    stride_seconds: float = DEFAULT_STRIDE_SECONDS,
    *, minimum_frames: int = 2,
) -> list[dict[str, int | float]]:
    times = np.asarray(relative_times, dtype=np.float64).reshape(-1)
    if window_seconds <= 0 or stride_seconds <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")
    if minimum_frames < 2:
        raise ValueError("minimum_frames must be at least two")
    if times.size < 2:
        return []
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("relative_times must be finite and strictly increasing")
    last_start = float(times[-1]) - window_seconds
    if last_start < -1e-12:
        return []
    count = int(np.floor((last_start + 1e-12) / stride_seconds)) + 1
    windows: list[dict[str, int | float]] = []
    for index in range(count):
        start_time = index * stride_seconds
        end_time = start_time + window_seconds
        start = int(np.searchsorted(times, start_time, side="left"))
        stop = int(np.searchsorted(times, end_time, side="left"))
        if stop - start < minimum_frames:
            continue
        selected = times[start:stop]
        delta = np.diff(selected)
        windows.append(
            {
                "window_index": index,
                "window_start_seconds": start_time,
                "window_end_seconds": end_time,
                "local_frame_start": start,
                "local_frame_stop": stop,
                "frame_count": stop - start,
                "first_frame_time_seconds": float(selected[0]),
                "last_frame_time_seconds": float(selected[-1]),
                "observed_duration_seconds": float(selected[-1] - selected[0]),
                "median_delta_t_ms": float(np.median(delta) * 1000.0),
                "window_max_interval_seconds": float(delta.max()),
            }
        )
    return windows


def create_window_manifest(
    recording_manifest: str | Path = DEFAULT_RECORDING_MANIFEST,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *, processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    stride_seconds: float = DEFAULT_STRIDE_SECONDS,
    minimum_frames: int = 2,
) -> Path:
    recordings = read_rows(recording_manifest)
    arrays: dict[str, np.ndarray] = {}
    output_rows: list[dict[str, object]] = []
    for row in recordings:
        relative_path = row["times_relative_path"]
        if relative_path not in arrays:
            arrays[relative_path] = np.load(
                Path(processed_root) / relative_path, mmap_mode="r", allow_pickle=False
            )
        recording_start = int(row["frame_start"])
        recording_stop = int(row["frame_stop"])
        times = np.asarray(arrays[relative_path][recording_start:recording_stop])
        for window in create_time_windows(
            times, window_seconds, stride_seconds, minimum_frames=minimum_frames
        ):
            local_start = int(window.pop("local_frame_start"))
            local_stop = int(window.pop("local_frame_stop"))
            assigned = dict(row)
            assigned.update(window)
            assigned["window_id"] = (
                f"{row['recording_id']}|window={int(window['window_index']):02d}"
            )
            assigned["frame_start"] = recording_start + local_start
            assigned["frame_stop"] = recording_start + local_stop
            output_rows.append(assigned)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDS)
        writer.writeheader(); writer.writerows(output_rows)
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_recording_manifest": str(recording_manifest),
                "recording_count": len(recordings), "window_count": len(output_rows),
                "window_seconds": window_seconds, "stride_seconds": stride_seconds,
                "minimum_frames": minimum_frames,
                "boundary_policy": "complete_windows_within_single_recording",
            }, indent=2,
        ), encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=DEFAULT_RECORDING_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--stride-seconds", type=float, default=DEFAULT_STRIDE_SECONDS)
    parser.add_argument("--minimum-frames", type=int, default=2)
    args = parser.parse_args()
    output = create_window_manifest(
        args.recordings, args.output, processed_root=args.processed_root,
        window_seconds=args.window_seconds, stride_seconds=args.stride_seconds,
        minimum_frames=args.minimum_frames,
    )
    print(f"Saved GJWiFi window manifest to: {output}")


if __name__ == "__main__":
    main()
