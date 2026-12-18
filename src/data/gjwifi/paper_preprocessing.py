"""Build the six-class, Hampel-filtered GJWiFi representation from the cache."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from src.data.manifest_io import write_manifest_rows

from .preprocessing import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PROCESSED_ROOT,
    INPUT_SIZE,
    MANIFEST_FIELDS,
)


DEFAULT_OUTPUT_ROOT = Path("data/processed/gjwifi/paper_amplitude_hampel")
DEFAULT_OUTPUT_MANIFEST = Path("data/manifests/gjwifi/paper_6class/recordings.csv")
HAMPEL_HALF_WINDOW = 16
HAMPEL_SIGMA = 3.0
MAD_TO_SIGMA = 1.4826

# The twelve published activity segments describe six semantic HAR classes.
ACTIVITY_TO_CLASS = {
    1: 0, 3: 0, 4: 0,       # no movement: sitting, lying, or standing still
    2: 1, 5: 1,             # falling
    6: 2, 8: 2,             # walking in either direction
    7: 3, 9: 3,             # turning in either direction
    10: 4, 11: 4,           # standing up or sitting down
    12: 5,                  # picking up a pen
}
CLASS_NAMES = (
    "no_movement",
    "falling",
    "walking",
    "turning",
    "sitting_down_or_standing_up",
    "picking_up_a_pen",
)


def six_class_label(activity: int) -> int:
    try:
        return ACTIVITY_TO_CLASS[int(activity)]
    except KeyError as error:
        raise ValueError(f"Unknown GJWiFi activity: {activity}") from error


def hampel_filter(
    values: np.ndarray,
    *,
    half_window: int = HAMPEL_HALF_WINDOW,
    sigma: float = HAMPEL_SIGMA,
) -> tuple[np.ndarray, int]:
    """Replace temporal outliers with the local median, independently per CSI stream."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != INPUT_SIZE:
        raise ValueError(f"Expected (frames, {INPUT_SIZE}) values, got {array.shape}")
    if half_window < 1 or sigma <= 0:
        raise ValueError("half_window and sigma must be positive")
    size = 2 * half_window + 1
    local_median = median_filter(array, size=(size, 1), mode="nearest")
    local_mad = median_filter(
        np.abs(array - local_median), size=(size, 1), mode="nearest"
    )
    scale = MAD_TO_SIGMA * local_mad
    outliers = np.abs(array - local_median) > sigma * scale
    filtered = np.where(outliers, local_median, array).astype(np.float32, copy=False)
    return filtered, int(outliers.sum())


def _read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty GJWiFi recording manifest: {path}")
    return rows


def prepare_paper_representation(
    source_manifest: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    source_root: str | Path = DEFAULT_PROCESSED_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_manifest: str | Path = DEFAULT_OUTPUT_MANIFEST,
    overwrite: bool = False,
) -> Path:
    """Invert log1p amplitude, apply Hampel filtering, and relabel all recordings."""
    rows = _read_rows(source_manifest)
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["subject"])].append(row)
    source_root = Path(source_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, object]] = []
    total_outliers = 0

    for position, (subject, subject_rows) in enumerate(sorted(grouped.items()), 1):
        signal_name = f"subject_{subject:02d}_signals.npy"
        time_name = f"subject_{subject:02d}_times.npy"
        signal_path = output_root / signal_name
        time_path = output_root / time_name
        used_frames = max(int(row["frame_stop"]) for row in subject_rows)
        if not overwrite and signal_path.exists() and time_path.exists():
            signals = np.load(signal_path, mmap_mode="r", allow_pickle=False)
            times = np.load(time_path, mmap_mode="r", allow_pickle=False)
            if signals.shape != (used_frames, INPUT_SIZE) or times.shape != (used_frames,):
                raise ValueError(f"Invalid existing paper cache for subject {subject}")
            subject_outliers = 0
        else:
            source_signals = np.load(
                source_root / subject_rows[0]["signals_relative_path"],
                mmap_mode="r",
                allow_pickle=False,
            )
            source_times = np.load(
                source_root / subject_rows[0]["times_relative_path"],
                mmap_mode="r",
                allow_pickle=False,
            )
            signal_tmp = signal_path.with_suffix(".npy.tmp")
            time_tmp = time_path.with_suffix(".npy.tmp")
            output_signals = np.lib.format.open_memmap(
                signal_tmp, mode="w+", dtype=np.float16,
                shape=(used_frames, INPUT_SIZE),
            )
            output_times = np.lib.format.open_memmap(
                time_tmp, mode="w+", dtype=np.float32, shape=(used_frames,)
            )
            subject_outliers = 0
            try:
                for row in subject_rows:
                    start, stop = int(row["frame_start"]), int(row["frame_stop"])
                    amplitude = np.expm1(
                        np.asarray(source_signals[start:stop], dtype=np.float32)
                    )
                    filtered, count = hampel_filter(amplitude)
                    output_signals[start:stop] = filtered.astype(np.float16)
                    output_times[start:stop] = source_times[start:stop]
                    subject_outliers += count
                output_signals.flush()
                output_times.flush()
                del output_signals, output_times
                signal_tmp.replace(signal_path)
                time_tmp.replace(time_path)
            finally:
                for temporary in (signal_tmp, time_tmp):
                    if temporary.exists():
                        temporary.unlink()
        total_outliers += subject_outliers
        for source_row in subject_rows:
            assigned: dict[str, object] = dict(source_row)
            assigned["label"] = six_class_label(int(source_row["activity"]))
            assigned["signals_relative_path"] = signal_name
            assigned["times_relative_path"] = time_name
            output_rows.append(assigned)
        print(
            f"GJWiFi paper preprocessing: {position}/{len(grouped)} subjects "
            f"(subject {subject}, replaced {subject_outliers} values)",
            flush=True,
        )

    output = Path(output_manifest)
    write_manifest_rows(output, output_rows, fieldnames=MANIFEST_FIELDS)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_manifest": str(source_manifest),
                "source_representation": "float16_log1p_amplitude_cache",
                "representation": "amplitude_hampel_filtered",
                "class_names": list(CLASS_NAMES),
                "activity_to_class": {
                    str(activity): label for activity, label in ACTIVITY_TO_CLASS.items()
                },
                "hampel_half_window": HAMPEL_HALF_WINDOW,
                "hampel_effective_window": 2 * HAMPEL_HALF_WINDOW + 1,
                "hampel_sigma": HAMPEL_SIGMA,
                "hampel_scale": "1.4826_times_local_mad",
                "replaced_value_count": total_outliers,
                "recording_count": len(output_rows),
                "subject_count": len(grouped),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = prepare_paper_representation(
        args.source_manifest,
        source_root=args.source_root,
        output_root=args.output_root,
        output_manifest=args.output_manifest,
        overwrite=args.overwrite,
    )
    print(f"Saved paper-compatible GJWiFi recordings to: {output}")


if __name__ == "__main__":
    main()
