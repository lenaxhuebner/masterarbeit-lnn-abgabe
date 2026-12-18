"""Compute leakage-free per-subcarrier normalization from EHUNAM train windows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import (
    DEFAULT_WINDOW_MANIFEST,
    FEATURE_REPRESENTATIONS,
    read_window_rows,
)
from .preprocessing import (
    DEFAULT_PROCESSED_ROOT,
    processed_phase_lrt_path,
    processed_recording_paths,
)


DEFAULT_NORMALIZATION_PATH = Path(
    "data/processed/ehunam/normalization/loso/"
    "fold_test_f_train_subcarrier_standardization.npz"
)
DEFAULT_LOSO_MANIFEST_DIR = Path("data/manifests/ehunam/loso")
DEFAULT_LOSO_NORMALIZATION_DIR = Path(
    "data/processed/ehunam/normalization/loso"
)


def normalization_path_for_manifest(
    manifest_path: str | Path,
    feature_representation: str = "amplitude",
) -> Path:
    """Return the default statistics path belonging to a window manifest."""
    if feature_representation not in FEATURE_REPRESENTATIONS:
        raise ValueError(
            f"Unknown feature representation: {feature_representation!r}"
        )
    manifest_path = Path(manifest_path)
    is_loso_fold = (
        manifest_path.parent.name == "loso"
        and manifest_path.stem.startswith("fold_test_")
    )
    if is_loso_fold:
        feature_label = (
            "subcarrier"
            if feature_representation == "amplitude"
            else feature_representation
        )
        return DEFAULT_LOSO_NORMALIZATION_DIR / (
            f"{manifest_path.stem}_train_{feature_label}_standardization.npz"
        )
    if feature_representation != "amplitude":
        return DEFAULT_NORMALIZATION_PATH.with_name(
            f"{manifest_path.stem}_train_{feature_representation}_standardization.npz"
        )
    return DEFAULT_NORMALIZATION_PATH


def merge_frame_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge adjacent or overlapping windows so each training frame counts once."""
    if not spans:
        return []
    merged = [list(span) for span in sorted(spans)]
    result = [merged[0]]
    for start, stop in merged[1:]:
        if start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], stop)
        else:
            result.append([start, stop])
    return [(start, stop) for start, stop in result]


def compute_training_statistics(
    manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    *,
    chunk_frames: int = 10_000,
    feature_representation: str = "amplitude",
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Stream train-only features and return mean, population std and counts."""
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    if feature_representation not in FEATURE_REPRESENTATIONS:
        raise ValueError(
            f"Unknown feature representation: {feature_representation!r}"
        )
    rows = read_window_rows(manifest_path)
    train_rows = [row for row in rows if row["split"] == "train"]
    if not train_rows:
        raise ValueError("Window manifest contains no training windows")

    by_recording: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in train_rows:
        by_recording[row["relative_path"]].append(
            (int(row["valid_frame_start"]), int(row["valid_frame_stop"]))
        )

    value_sum: np.ndarray | None = None
    squared_sum: np.ndarray | None = None
    frame_count = 0
    total_files = len(by_recording)
    for file_index, (relative_path, spans) in enumerate(
        sorted(by_recording.items()), start=1
    ):
        amplitudes_path, _ = processed_recording_paths(
            relative_path, processed_root
        )
        phase_path = processed_phase_lrt_path(relative_path, processed_root)
        needs_amplitude = feature_representation != "phase_lrt"
        needs_phase = feature_representation != "amplitude"
        if needs_amplitude and not amplitudes_path.exists():
            raise FileNotFoundError(
                f"Processed amplitudes missing: {amplitudes_path}. "
                "Run python -m src.data.ehunam.preprocessing first."
            )
        if needs_phase and not phase_path.exists():
            raise FileNotFoundError(
                f"Processed LRT phase missing: {phase_path}. Run "
                "python -m src.data.ehunam.preprocessing --include-phase-lrt first."
            )
        amplitudes = (
            np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
            if needs_amplitude
            else None
        )
        phases = (
            np.load(phase_path, mmap_mode="r", allow_pickle=False)
            if needs_phase
            else None
        )
        reference = amplitudes if amplitudes is not None else phases
        assert reference is not None
        if reference.ndim != 2:
            raise ValueError(f"Expected two-dimensional features for {relative_path}")
        if amplitudes is not None and amplitudes.shape != reference.shape:
            raise ValueError(f"Inconsistent amplitudes for {relative_path}")
        if phases is not None and phases.shape != reference.shape:
            raise ValueError(f"Inconsistent LRT phases for {relative_path}")
        feature_count = reference.shape[1] * (
            2 if feature_representation == "amplitude_phase_lrt" else 1
        )
        if value_sum is None:
            value_sum = np.zeros(feature_count, dtype=np.float64)
            squared_sum = np.zeros(feature_count, dtype=np.float64)
        elif feature_count != value_sum.size:
            raise ValueError("Processed recordings have inconsistent feature counts")

        # Fenster sind aktuell nicht ueberlappend. Das Zusammenfassen verhindert
        # dennoch eine doppelte Gewichtung, falls spaeter ueberlappende Indizes
        # fuer eine andere Experimentvariante verwendet werden.
        for start, stop in merge_frame_spans(spans):
            if not 0 <= start < stop <= reference.shape[0]:
                raise IndexError(
                    f"Invalid training slice [{start}:{stop}] in {relative_path}"
                )
            for chunk_start in range(start, stop, chunk_frames):
                chunk_stop = min(chunk_start + chunk_frames, stop)
                amplitude_chunk = (
                    amplitudes[chunk_start:chunk_stop]
                    if amplitudes is not None
                    else None
                )
                phase_chunk = (
                    phases[chunk_start:chunk_stop] if phases is not None else None
                )
                if feature_representation == "amplitude":
                    chunk = amplitude_chunk
                elif feature_representation == "phase_lrt":
                    chunk = phase_chunk
                else:
                    assert amplitude_chunk is not None and phase_chunk is not None
                    chunk = np.concatenate((amplitude_chunk, phase_chunk), axis=1)
                assert chunk is not None
                value_sum += np.sum(chunk, axis=0, dtype=np.float64)
                # Die Multiplikation wird explizit in float64 ausgefuehrt, damit
                # die Varianz ueber Millionen Frames numerisch stabil bleibt.
                squared_sum += np.sum(
                    np.asarray(chunk, dtype=np.float64) ** 2,
                    axis=0,
                    dtype=np.float64,
                )
                frame_count += chunk.shape[0]
        print(
            f"Normalization statistics: {file_index}/{total_files} recordings",
            flush=True,
        )

    if value_sum is None or squared_sum is None or frame_count == 0:
        raise ValueError("No training frames were available for normalization")
    mean = value_sum / frame_count
    variance = np.maximum(squared_sum / frame_count - mean**2, 0.0)
    standard_deviation = np.sqrt(variance)
    # Konstante Kanaele duerfen nicht zu einer Division durch null fuehren.
    standard_deviation[standard_deviation < 1e-6] = 1.0
    return mean, standard_deviation, frame_count, len(train_rows)


def save_normalization(
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    frame_count: int,
    window_count: int,
    output_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    *,
    source_manifest: str | Path = DEFAULT_WINDOW_MANIFEST,
    training_subjects: tuple[str, ...] | None = None,
    feature_representation: str = "amplitude",
) -> Path:
    """Persist train-derived statistics and their provenance."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        mean=np.asarray(mean, dtype=np.float32),
        standard_deviation=np.asarray(standard_deviation, dtype=np.float32),
        frame_count=np.asarray(frame_count, dtype=np.int64),
        window_count=np.asarray(window_count, dtype=np.int64),
    )
    output_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_manifest": str(source_manifest),
                "source_split": "train",
                "training_subjects": list(training_subjects or ()),
                "method": (
                    "per_subcarrier_standardization"
                    if feature_representation == "amplitude"
                    else "per_feature_standardization"
                ),
                "feature_representation": feature_representation,
                "receiver_specific": False,
                "frame_count": frame_count,
                "window_count": window_count,
                "subcarrier_count": int(mean.size),
                "variance_ddof": 0,
                "applied_to": ["train", "validation", "test"],
                "times_normalized": False,
                "delta_times_normalized": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_path


def create_normalization(
    manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    output_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    *,
    chunk_frames: int = 10_000,
    feature_representation: str = "amplitude",
) -> Path:
    """Compute and save the default EHUNAM training standardization."""
    mean, std, frame_count, window_count = compute_training_statistics(
        manifest_path,
        processed_root,
        chunk_frames=chunk_frames,
        feature_representation=feature_representation,
    )
    training_subjects = tuple(
        sorted(
            {
                row["subject"]
                for row in read_window_rows(manifest_path)
                if row["split"] == "train"
            }
        )
    )
    return save_normalization(
        mean,
        std,
        frame_count,
        window_count,
        output_path,
        source_manifest=manifest_path,
        training_subjects=training_subjects,
        feature_representation=feature_representation,
    )


def create_loso_normalizations(
    manifest_dir: str | Path = DEFAULT_LOSO_MANIFEST_DIR,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    output_dir: str | Path = DEFAULT_LOSO_NORMALIZATION_DIR,
    *,
    chunk_frames: int = 10_000,
    feature_representation: str = "amplitude",
) -> dict[str, Path]:
    """Compute separate train-only statistics for every outer LOSO fold."""
    manifest_dir = Path(manifest_dir)
    output_dir = Path(output_dir)
    manifests = sorted(manifest_dir.glob("fold_test_*.csv"))
    if not manifests:
        raise FileNotFoundError(f"No LOSO manifests found in {manifest_dir}")

    outputs = {}
    for manifest_path in manifests:
        test_subject = manifest_path.stem.removeprefix("fold_test_")
        output_path = normalization_path_for_manifest(
            manifest_path, feature_representation
        )
        if output_dir != DEFAULT_LOSO_NORMALIZATION_DIR:
            output_path = output_dir / output_path.name
        print(
            f"Computing normalization for test subject {test_subject}",
            flush=True,
        )
        outputs[test_subject] = create_normalization(
            manifest_path,
            processed_root,
            output_path,
            chunk_frames=chunk_frames,
            feature_representation=feature_representation,
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_WINDOW_MANIFEST)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--chunk-frames", type=int, default=10_000)
    parser.add_argument(
        "--feature-representation",
        choices=FEATURE_REPRESENTATIONS,
        default="amplitude",
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Compute one train-only normalization for every outer LOSO fold.",
    )
    parser.add_argument(
        "--loso-manifest-dir", type=Path, default=DEFAULT_LOSO_MANIFEST_DIR
    )
    parser.add_argument(
        "--loso-output-dir", type=Path, default=DEFAULT_LOSO_NORMALIZATION_DIR
    )
    args = parser.parse_args()

    if args.loso:
        outputs = create_loso_normalizations(
            args.loso_manifest_dir,
            args.processed_root,
            args.loso_output_dir,
            chunk_frames=args.chunk_frames,
            feature_representation=args.feature_representation,
        )
        for test_subject, output in outputs.items():
            with np.load(output) as statistics:
                print(
                    f"test_subject={test_subject} output={output} "
                    f"frames={int(statistics['frame_count'])} "
                    f"windows={int(statistics['window_count'])}"
                )
        return

    output_path = args.output or normalization_path_for_manifest(
        args.manifest, args.feature_representation
    )
    output = create_normalization(
        args.manifest,
        args.processed_root,
        output_path,
        chunk_frames=args.chunk_frames,
        feature_representation=args.feature_representation,
    )
    with np.load(output) as statistics:
        print(f"Saved train-only normalization to: {output}")
        print(f"Training frames: {int(statistics['frame_count'])}")
        print(f"Training windows: {int(statistics['window_count'])}")
        print(f"Features: {statistics['mean'].size}")


if __name__ == "__main__":
    main()
