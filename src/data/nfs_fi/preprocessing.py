"""Convert large NFS-Fi MATLAB domains into random-access NumPy shards."""

import argparse
import csv
import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from src.data.manifest_io import write_manifest_rows


DEFAULT_RAW_ROOT = Path("data/raw/nfs_fi")
DEFAULT_PROCESSED_ROOT = Path("data/processed/nfs_fi/ratio_features")
DEFAULT_MANIFEST_PATH = Path("data/manifests/nfs_fi/samples.csv")
SUBCARRIER_COUNT = 117
CSI_STREAM_COUNT = 2
RSSI_COUNT = 3
INPUT_SIZE = RSSI_COUNT + 3 * SUBCARRIER_COUNT
FEATURE_LAYOUT = (
    "rssi[3], log1p(abs(csi_stream_1*conj(csi_stream_2)))[117], "
    "cos(angle(csi_ratio))[117], sin(angle(csi_ratio))[117]"
)
MANIFEST_FIELDS = (
    "sample_id",
    "domain",
    "raw_domain",
    "domain_corrected",
    "label",
    "scenario",
    "source_relative_path",
    "signals_relative_path",
    "times_relative_path",
    "frame_start",
    "frame_stop",
    "frame_count",
    "duration_seconds",
    "mean_interval_seconds",
    "max_interval_seconds",
    "timestamp_reordered",
)


def domain_source_path(raw_root: str | Path, domain: int) -> Path:
    """Resolve the published archive group for one subject/domain."""
    if not 0 <= domain <= 55:
        raise ValueError("domain must be between 0 and 55")
    group = (
        "Raw_Data0-15"
        if domain <= 15
        else "Raw_Data16-35"
        if domain <= 35
        else "Raw_Data36-55"
    )
    return Path(raw_root) / group / f"Data_Domain{domain}.mat"


def domain_cache_paths(
    processed_root: str | Path, domain: int
) -> tuple[Path, Path, Path]:
    root = Path(processed_root)
    return (
        root / f"domain_{domain:02d}_signals.npy",
        root / f"domain_{domain:02d}_times.npy",
        root / f"domain_{domain:02d}_samples.csv",
    )


def _ratio_features(csi: np.ndarray, rssi: np.ndarray) -> np.ndarray:
    """Reproduce the official antenna-ratio features without time embedding."""
    csi = np.asarray(csi)
    rssi = np.asarray(rssi)
    if csi.ndim != 2 or csi.shape[1] != CSI_STREAM_COUNT * SUBCARRIER_COUNT:
        raise ValueError(
            f"Expected CSI shape (frames, 234), got {csi.shape}"
        )
    if rssi.ndim == 1:
        rssi = rssi[:, None]
    if rssi.shape != (csi.shape[0], RSSI_COUNT):
        raise ValueError(
            f"Expected RSSI shape {(csi.shape[0], RSSI_COUNT)}, got {rssi.shape}"
        )
    ratio = csi[:, :SUBCARRIER_COUNT] * np.conj(csi[:, SUBCARRIER_COUNT:])
    finite = np.isfinite(ratio)
    safe_ratio = np.where(finite, ratio, 0.0)
    angle = np.angle(safe_ratio)
    features = np.concatenate(
        (
            rssi.astype(np.float32, copy=False),
            np.log1p(np.abs(safe_ratio)).astype(np.float32, copy=False),
            np.cos(angle).astype(np.float32, copy=False),
            np.sin(angle).astype(np.float32, copy=False),
        ),
        axis=1,
    )
    if features.shape[1] != INPUT_SIZE or not np.all(np.isfinite(features)):
        raise ValueError("NFS-Fi feature conversion produced invalid values")
    return features


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.setdefault("timestamp_reordered", "0")
        row.setdefault("raw_domain", row["domain"])
        row.setdefault("domain_corrected", "0")
    return rows


def _hdf5_value(value: h5py.Dataset) -> np.ndarray:
    """Decode one numeric MATLAB v7.3 dataset into NumPy layout."""
    array = np.asarray(value)
    if array.dtype.fields and {"real", "imag"} <= set(array.dtype.fields):
        array = array["real"] + 1j * array["imag"]
    return array.T


class _Hdf5Sample:
    """Lazily decode one MATLAB v7.3 struct to avoid loading CSI twice."""

    def __init__(self, group: h5py.Group) -> None:
        self.group = group

    @property
    def csi(self) -> np.ndarray:
        return _hdf5_value(self.group["csi"])

    @property
    def rssi(self) -> np.ndarray:
        return _hdf5_value(self.group["rssi"])

    @property
    def time(self) -> np.ndarray:
        return _hdf5_value(self.group["time"]).reshape(-1)

    @property
    def flag_cond_satisfied(self) -> int:
        return int(_hdf5_value(self.group["flag_cond_satisfied"]).item())


@contextmanager
def _open_domain(source: Path):
    """Yield a format-independent view over MATLAB v5 or v7.3 data."""
    try:
        content = loadmat(
            source,
            squeeze_me=True,
            struct_as_record=False,
            variable_names=["Data", "Domain", "Label", "Scena"],
        )
    except NotImplementedError:
        with h5py.File(source, "r") as content:
            data = content["Data"]

            def sample_at(index: int) -> _Hdf5Sample:
                return _Hdf5Sample(content[data[index, 0]])

            yield (
                len(data),
                sample_at,
                np.asarray(content["Domain"]).reshape(-1),
                np.asarray(content["Label"]).reshape(-1),
                np.asarray(content["Scena"]).reshape(-1),
            )
    else:
        samples = np.atleast_1d(content["Data"])
        yield (
            samples.size,
            lambda index: samples.flat[index],
            np.atleast_1d(content["Domain"]).reshape(-1),
            np.atleast_1d(content["Label"]).reshape(-1),
            np.atleast_1d(content["Scena"]).reshape(-1),
        )


def _validate_existing_cache(
    signals_path: Path, times_path: Path, manifest_path: Path
) -> list[dict[str, str]]:
    rows = _read_rows(manifest_path)
    if not rows:
        raise ValueError(f"Empty NFS-Fi shard manifest: {manifest_path}")
    signals = np.load(signals_path, mmap_mode="r", allow_pickle=False)
    times = np.load(times_path, mmap_mode="r", allow_pickle=False)
    expected_frames = int(rows[-1]["frame_stop"])
    if signals.shape != (expected_frames, INPUT_SIZE) or signals.dtype != np.float16:
        raise ValueError(f"Invalid NFS-Fi signal cache: {signals_path}")
    if times.shape != (expected_frames,) or times.dtype != np.float32:
        raise ValueError(f"Invalid NFS-Fi time cache: {times_path}")
    return rows


def prepare_domain(
    domain: int,
    *,
    raw_root: str | Path = DEFAULT_RAW_ROOT,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    overwrite: bool = False,
    reserve_gib: float = 1.0,
) -> list[dict[str, object]]:
    """Prepare one subject as two memory-mapped arrays and a sample index."""
    source = domain_source_path(raw_root, domain)
    signals_path, times_path, domain_manifest = domain_cache_paths(
        processed_root, domain
    )
    if (
        not overwrite
        and signals_path.exists()
        and times_path.exists()
        and domain_manifest.exists()
    ):
        return [
            dict(row)
            for row in _validate_existing_cache(
                signals_path, times_path, domain_manifest
            )
        ]
    if not source.exists():
        raise FileNotFoundError(source)

    with _open_domain(source) as (
        sample_count,
        sample_at,
        domains,
        labels,
        scenarios,
    ):
        if not (sample_count == domains.size == labels.size == scenarios.size):
            raise ValueError(f"Inconsistent arrays in {source}")
        valid_indices = [
            index
            for index in range(sample_count)
            if int(sample_at(index).flag_cond_satisfied) == 1
        ]
        frame_counts = [
            int(np.asarray(sample_at(index).time).size) for index in valid_indices
        ]
        total_frames = sum(frame_counts)
        required = total_frames * (
            INPUT_SIZE * np.dtype(np.float16).itemsize
            + np.dtype(np.float32).itemsize
        )
        Path(processed_root).mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(Path(processed_root).parent).free
        reserve = int(reserve_gib * 1024**3)
        if required + reserve > free:
            raise OSError(
                f"Insufficient disk space for domain {domain}: need "
                f"{required / 1024**3:.2f} GiB plus {reserve_gib:.1f} GiB reserve, "
                f"but only {free / 1024**3:.2f} GiB are free"
            )

        signals_path.parent.mkdir(parents=True, exist_ok=True)
        signal_tmp = signals_path.with_suffix(signals_path.suffix + ".tmp")
        time_tmp = times_path.with_suffix(times_path.suffix + ".tmp")
        rows: list[dict[str, object]] = []
        try:
            signal_output = np.lib.format.open_memmap(
                signal_tmp,
                mode="w+",
                dtype=np.float16,
                shape=(total_frames, INPUT_SIZE),
            )
            time_output = np.lib.format.open_memmap(
                time_tmp, mode="w+", dtype=np.float32, shape=(total_frames,)
            )
            cursor = 0
            for source_index, frame_count in zip(valid_indices, frame_counts):
                sample = sample_at(source_index)
                time = np.asarray(sample.time, dtype=np.float64).reshape(-1)
                csi = np.asarray(sample.csi)
                rssi = np.asarray(sample.rssi)
                if time.size != frame_count or not np.all(np.isfinite(time)):
                    raise ValueError(
                        f"Invalid time axis in domain {domain}, sample {source_index}"
                    )
                order = np.argsort(time, kind="stable")
                reordered = not np.array_equal(order, np.arange(frame_count))
                if reordered:
                    time = time[order]
                    csi = csi[order]
                    rssi = rssi[order]
                if frame_count < 2 or np.any(np.diff(time) <= 0):
                    raise ValueError(
                        f"Non-increasing time axis in domain {domain}, "
                        f"sample {source_index}, even after stable sorting"
                    )
                features = _ratio_features(csi, rssi)
                if features.shape[0] != frame_count:
                    raise ValueError("Feature and timestamp lengths differ")
                stop = cursor + frame_count
                signal_output[cursor:stop] = features.astype(np.float16)
                relative_time = time - time[0]
                time_output[cursor:stop] = relative_time.astype(np.float32)
                delta = np.diff(relative_time)
                rows.append(
                    {
                        "sample_id": f"domain={domain}|sample={source_index}",
                        # The published Data_Domain53 file contains one
                        # contiguous activity block whose internal Domain
                        # value is incorrectly set to 54. The source filename
                        # is the subject-level storage contract for all files.
                        "domain": domain,
                        "raw_domain": int(domains[source_index]),
                        "domain_corrected": int(
                            int(domains[source_index]) != domain
                        ),
                        "label": int(labels[source_index]),
                        "scenario": int(scenarios[source_index]),
                        "source_relative_path": source.relative_to(
                            Path(raw_root)
                        ).as_posix(),
                        "signals_relative_path": signals_path.name,
                        "times_relative_path": times_path.name,
                        "frame_start": cursor,
                        "frame_stop": stop,
                        "frame_count": frame_count,
                        "duration_seconds": float(relative_time[-1]),
                        "mean_interval_seconds": float(delta.mean()),
                        "max_interval_seconds": float(delta.max()),
                        "timestamp_reordered": int(reordered),
                    }
                )
                cursor = stop
            signal_output.flush()
            time_output.flush()
            del signal_output, time_output
            signal_tmp.replace(signals_path)
            time_tmp.replace(times_path)
            write_manifest_rows(domain_manifest, rows, fieldnames=MANIFEST_FIELDS)
        finally:
            for temporary in (signal_tmp, time_tmp):
                if temporary.exists():
                    temporary.unlink()
    _validate_existing_cache(signals_path, times_path, domain_manifest)
    return rows

def prepare_dataset(
    domains: tuple[int, ...] = tuple(range(56)),
    *,
    raw_root: str | Path = DEFAULT_RAW_ROOT,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    overwrite: bool = False,
) -> Path:
    """Prepare requested domains and write their combined sample manifest."""
    all_rows: list[dict[str, object]] = []
    for position, domain in enumerate(domains, start=1):
        rows = prepare_domain(
            domain,
            raw_root=raw_root,
            processed_root=processed_root,
            overwrite=overwrite,
        )
        all_rows.extend(rows)
        print(
            f"NFS-Fi preprocessing: {position}/{len(domains)} domains "
            f"(domain {domain}, {len(rows)} valid samples)",
            flush=True,
        )
    manifest_path = Path(manifest_path)
    write_manifest_rows(manifest_path, all_rows, fieldnames=MANIFEST_FIELDS)
    metadata = {
        "domains": list(domains),
        "sample_count": len(all_rows),
        "frame_count": sum(int(row["frame_count"]) for row in all_rows),
        "subcarrier_count": SUBCARRIER_COUNT,
        "csi_stream_count": CSI_STREAM_COUNT,
        "rssi_count": RSSI_COUNT,
        "input_size": INPUT_SIZE,
        "feature_layout": FEATURE_LAYOUT,
        "signal_storage_dtype": "float16",
        "model_dtype": "float32",
        "time_storage_dtype": "float32",
        "temporal_interpolation": False,
        "official_time_embedding_in_signals": False,
        "non_monotonic_timestamp_policy": "stable_sort_packets_by_timestamp",
        "domain_metadata_policy": "source_filename_is_authoritative",
        "domain_metadata_correction_count": sum(
            int(row["domain_corrected"]) for row in all_rows
        ),
    }
    manifest_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--domains", type=int, nargs="+", default=list(range(56)))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    domains = tuple(args.domains)
    if len(set(domains)) != len(domains) or any(not 0 <= item <= 55 for item in domains):
        parser.error("--domains must contain unique values from 0 to 55")
    output = prepare_dataset(
        domains,
        raw_root=args.raw_root,
        processed_root=args.processed_root,
        manifest_path=args.manifest,
        overwrite=args.overwrite,
    )
    print(f"Saved NFS-Fi sample manifest to: {output}")


if __name__ == "__main__":
    main()
