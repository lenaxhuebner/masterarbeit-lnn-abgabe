"""Persist cleaned EHUNAM CSI features and time axes as memory-mapped NPY files."""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .manifest import (
    DEFAULT_TRAINING_CANDIDATES_OUTPUT_PATH as DEFAULT_RECORDING_MANIFEST,
)
from .loading import active_subcarrier_indices, load_recording
from .phase import sanitize_phase_lrt
from .splitting import read_manifest


DEFAULT_PROCESSED_ROOT = Path("data/processed/ehunam/recordings")
DEFAULT_CACHE_MANIFEST = Path("data/processed/ehunam/recordings_manifest.csv")
CACHE_MANIFEST_FIELDS = [
    "relative_path",
    "amplitudes_path",
    "relative_times_path",
    "valid_frame_count",
    "active_subcarrier_count",
    "amplitudes_bytes",
    "phase_lrt_path",
    "phase_lrt_bytes",
    "relative_times_bytes",
]


def processed_recording_paths(
    relative_path: str | Path,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
) -> tuple[Path, Path]:
    """Return deterministic cache paths while preserving the sampling folder."""
    relative_path = Path(relative_path)
    base = Path(processed_root) / relative_path.parent / relative_path.stem
    return (
        base.with_name(f"{base.name}_amplitudes.npy"),
        base.with_name(f"{base.name}_relative_times.npy"),
    )


def processed_phase_lrt_path(
    relative_path: str | Path,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
) -> Path:
    """Return the cache path for frame-wise LRT-sanitized phase values."""
    relative_path = Path(relative_path)
    base = Path(processed_root) / relative_path.parent / relative_path.stem
    return base.with_name(f"{base.name}_phase_lrt.npy")


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Write beside the target and rename only after a complete successful save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_cached_recording(
    amplitudes_path: Path,
    relative_times_path: Path,
    expected_frames: int,
    expected_subcarriers: int,
) -> None:
    """Reject incomplete or stale cache files before silently reusing them."""
    amplitudes = np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
    times = np.load(relative_times_path, mmap_mode="r", allow_pickle=False)
    if amplitudes.shape != (expected_frames, expected_subcarriers):
        raise ValueError(
            f"Unexpected cached amplitude shape in {amplitudes_path}: "
            f"{amplitudes.shape}, expected {(expected_frames, expected_subcarriers)}"
        )
    if amplitudes.dtype != np.float32:
        raise ValueError(f"Cached amplitudes must be float32: {amplitudes_path}")
    if times.shape != (expected_frames,) or times.dtype != np.float64:
        raise ValueError(f"Unexpected cached time axis in {relative_times_path}")


def _validate_cached_phase_lrt(
    phase_path: Path,
    expected_frames: int,
    expected_subcarriers: int,
) -> None:
    phases = np.load(phase_path, mmap_mode="r", allow_pickle=False)
    if phases.shape != (expected_frames, expected_subcarriers):
        raise ValueError(
            f"Unexpected cached LRT phase shape in {phase_path}: {phases.shape}, "
            f"expected {(expected_frames, expected_subcarriers)}"
        )
    if phases.dtype != np.float32:
        raise ValueError(f"Cached LRT phases must be float32: {phase_path}")


def _atomic_save_phase_lrt(
    path: Path,
    csi: np.ndarray,
    active_subcarriers: np.ndarray,
    *,
    chunk_frames: int = 10_000,
) -> None:
    """Sanitize and persist phase values in bounded-memory frame chunks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    try:
        output = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=(csi.shape[0], active_subcarriers.size),
        )
        for start in range(0, csi.shape[0], chunk_frames):
            stop = min(start + chunk_frames, csi.shape[0])
            active_csi = csi[start:stop, active_subcarriers]
            output[start:stop] = sanitize_phase_lrt(active_csi)
        output.flush()
        del output
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_recording(
    raw_path: str | Path,
    relative_path: str | Path,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    *,
    overwrite: bool = False,
    include_phase_lrt: bool = False,
) -> dict[str, str | int]:
    """Prepare one receiver recording without modifying its MAT source file."""
    raw_path = Path(raw_path)
    amplitudes_path, times_path = processed_recording_paths(
        relative_path, processed_root
    )
    phase_lrt_path = processed_phase_lrt_path(relative_path, processed_root)
    amplitudes_cached = amplitudes_path.exists() and times_path.exists() and not overwrite
    if amplitudes_cached:
        amplitudes = np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
        _validate_cached_recording(
            amplitudes_path,
            times_path,
            amplitudes.shape[0],
            amplitudes.shape[1],
        )
    else:
        recording = load_recording(raw_path)
        active = active_subcarrier_indices(
            recording.csi.shape[1],
            recording.metadata.bandwidth_mhz,
            recording.metadata.environment_name,
        )
        # Nur die Frequenzdimension wird technisch bereinigt. Jeder gueltige
        # zeitliche Messpunkt und seine originale Zeitposition bleiben erhalten.
        amplitudes = np.abs(recording.valid_csi[:, active]).astype(np.float32)
        relative_times = recording.relative_times.astype(np.float64, copy=False)
        _atomic_save_npy(amplitudes_path, amplitudes)
        _atomic_save_npy(times_path, relative_times)
        _validate_cached_recording(
            amplitudes_path,
            times_path,
            amplitudes.shape[0],
            amplitudes.shape[1],
        )

    if include_phase_lrt:
        cached_amplitudes = np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
        if phase_lrt_path.exists() and not overwrite:
            _validate_cached_phase_lrt(
                phase_lrt_path,
                cached_amplitudes.shape[0],
                cached_amplitudes.shape[1],
            )
        else:
            # Existing amplitude caches can be extended without rewriting them.
            # The raw complex CSI is loaded only when the phase cache is absent.
            if not amplitudes_cached:
                phase_recording = recording
                phase_active = active
            else:
                phase_recording = load_recording(raw_path)
                phase_active = active_subcarrier_indices(
                    phase_recording.csi.shape[1],
                    phase_recording.metadata.bandwidth_mhz,
                    phase_recording.metadata.environment_name,
                )
            _atomic_save_phase_lrt(
                phase_lrt_path,
                phase_recording.valid_csi,
                phase_active,
            )
            _validate_cached_phase_lrt(
                phase_lrt_path,
                cached_amplitudes.shape[0],
                cached_amplitudes.shape[1],
            )

    cached_amplitudes = np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
    cached_times = np.load(times_path, mmap_mode="r", allow_pickle=False)
    return {
        "relative_path": Path(relative_path).as_posix(),
        "amplitudes_path": amplitudes_path.as_posix(),
        "relative_times_path": times_path.as_posix(),
        "valid_frame_count": int(cached_amplitudes.shape[0]),
        "active_subcarrier_count": int(cached_amplitudes.shape[1]),
        "amplitudes_bytes": int(cached_amplitudes.nbytes),
        "phase_lrt_path": phase_lrt_path.as_posix() if include_phase_lrt else "",
        "phase_lrt_bytes": int(phase_lrt_path.stat().st_size)
        if include_phase_lrt
        else 0,
        "relative_times_bytes": int(cached_times.nbytes),
    }


def _required_bytes(
    rows: list[dict[str, str]], *, include_phase_lrt: bool = False
) -> int:
    """Estimate uncompressed float32 amplitudes plus float64 time axes."""
    base = sum(
        int(row["valid_frame_count"])
        * (int(row["active_subcarrier_count"]) * np.dtype(np.float32).itemsize + 8)
        for row in rows
    )
    if include_phase_lrt:
        base += sum(
            int(row["valid_frame_count"])
            * int(row["active_subcarrier_count"])
            * np.dtype(np.float32).itemsize
            for row in rows
        )
    return base


def _missing_required_bytes(
    rows: list[dict[str, str]],
    processed_root: str | Path,
    overwrite: bool,
    include_phase_lrt: bool,
) -> int:
    """Estimate only outputs that still need to be written on a resumed run."""
    if overwrite:
        return _required_bytes(rows, include_phase_lrt=include_phase_lrt)
    required = 0
    for row in rows:
        amplitudes_path, times_path = processed_recording_paths(
            row["relative_path"], processed_root
        )
        if not amplitudes_path.exists() or not times_path.exists():
            required += _required_bytes(
                [row], include_phase_lrt=include_phase_lrt
            )
        elif include_phase_lrt and not processed_phase_lrt_path(
            row["relative_path"], processed_root
        ).exists():
            required += (
                int(row["valid_frame_count"])
                * int(row["active_subcarrier_count"])
                * np.dtype(np.float32).itemsize
            )
    return required


def write_cache_manifest(rows: list[dict[str, object]], path: str | Path) -> Path:
    """Write a reproducible map from MAT sources to processed arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CACHE_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def prepare_recordings(
    manifest_path: str | Path = DEFAULT_RECORDING_MANIFEST,
    data_root: str | Path = "data/raw/ehunam",
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    cache_manifest_path: str | Path = DEFAULT_CACHE_MANIFEST,
    *,
    overwrite: bool = False,
    limit: int | None = None,
    reserve_gib: float = 5.0,
    include_phase_lrt: bool = False,
) -> tuple[list[dict[str, object]], Path]:
    """Prepare all selected receiver files, resuming valid existing outputs."""
    rows, _ = read_manifest(manifest_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]

    required = _missing_required_bytes(
        rows, processed_root, overwrite, include_phase_lrt
    )
    free = shutil.disk_usage(Path(processed_root).parent).free
    reserve = int(reserve_gib * 1024**3)
    if required + reserve > free:
        raise OSError(
            f"Insufficient disk space: need approximately {required / 1024**3:.2f} "
            f"GiB plus {reserve_gib:.1f} GiB reserve, but only "
            f"{free / 1024**3:.2f} GiB are free"
        )

    start = time.perf_counter()
    cached_rows: list[dict[str, object]] = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        item_start = time.perf_counter()
        cached = prepare_recording(
            Path(data_root) / row["relative_path"],
            row["relative_path"],
            processed_root,
            overwrite=overwrite,
            include_phase_lrt=include_phase_lrt,
        )
        expected_frames = int(row["valid_frame_count"])
        expected_subcarriers = int(row["active_subcarrier_count"])
        if int(cached["valid_frame_count"]) != expected_frames:
            raise ValueError(
                f"Processed frame count for {row['relative_path']} is "
                f"{cached['valid_frame_count']}, expected {expected_frames}"
            )
        if int(cached["active_subcarrier_count"]) != expected_subcarriers:
            raise ValueError(
                f"Processed subcarrier count for {row['relative_path']} is "
                f"{cached['active_subcarrier_count']}, expected {expected_subcarriers}"
            )
        cached_rows.append(cached)
        print(
            f"[{index:3d}/{total}] {row['relative_path']} | "
            f"{time.perf_counter() - item_start:.2f} s"
        )
    output = write_cache_manifest(cached_rows, cache_manifest_path)
    metadata_path = Path(cache_manifest_path).with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "source_manifest": str(manifest_path),
                "recording_count": len(cached_rows),
                "total_amplitudes_bytes": sum(
                    int(row["amplitudes_bytes"]) for row in cached_rows
                ),
                "total_phase_lrt_bytes": sum(
                    int(row["phase_lrt_bytes"]) for row in cached_rows
                ),
                "total_relative_times_bytes": sum(
                    int(row["relative_times_bytes"]) for row in cached_rows
                ),
                "elapsed_seconds": time.perf_counter() - start,
                "amplitude_dtype": "float32",
                "phase_lrt_dtype": "float32" if include_phase_lrt else None,
                "phase_processing": (
                    "framewise_linear_regression_transformation_no_temporal_smoothing"
                    if include_phase_lrt
                    else None
                ),
                "time_dtype": "float64",
                "temporal_aggregation": False,
                "normalization": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cached_rows, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RECORDING_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ehunam"))
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reserve-gib", type=float, default=5.0)
    parser.add_argument(
        "--include-phase-lrt",
        action="store_true",
        help="Also cache frame-wise linear-regression-sanitized CSI phase.",
    )
    args = parser.parse_args()

    rows, output = prepare_recordings(
        args.manifest,
        args.data_root,
        args.processed_root,
        args.cache_manifest,
        overwrite=args.overwrite,
        limit=args.limit,
        reserve_gib=args.reserve_gib,
        include_phase_lrt=args.include_phase_lrt,
    )
    total_bytes = sum(
        int(row["amplitudes_bytes"])
        + int(row["phase_lrt_bytes"])
        + int(row["relative_times_bytes"])
        for row in rows
    )
    print(f"Saved cache manifest to: {output}")
    print(f"Prepared size: {total_bytes / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
