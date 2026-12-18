"""Train-only feature normalization for NFS-Fi folds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .preprocessing import DEFAULT_PROCESSED_ROOT, INPUT_SIZE
from .splitting import DEFAULT_OUTPUT_DIR as DEFAULT_MANIFEST_DIR, read_rows


DEFAULT_OUTPUT_DIR = Path(
    "data/processed/nfs_fi/normalization/group_test_sample_validation_90_10"
)


def normalization_path_for_manifest(manifest_path: str | Path) -> Path:
    manifest = Path(manifest_path)
    return (
        DEFAULT_OUTPUT_DIR.parent
        / manifest.parent.name
        / f"{manifest.stem}_train_standardization.npz"
    )


def compute_statistics(
    manifest_path: str | Path,
    *,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
    chunk_frames: int = 20_000,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    rows = [row for row in read_rows(manifest_path) if row["split"] == "train"]
    if not rows:
        raise ValueError("NFS-Fi fold has no training samples")
    by_shard: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        by_shard[row["signals_relative_path"]].append(
            (int(row["frame_start"]), int(row["frame_stop"]))
        )
    value_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    squared_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    frame_count = 0
    for shard_index, (relative_path, spans) in enumerate(sorted(by_shard.items()), 1):
        values = np.load(
            Path(processed_root) / relative_path, mmap_mode="r", allow_pickle=False
        )
        for start, stop in spans:
            for chunk_start in range(start, stop, chunk_frames):
                chunk_stop = min(chunk_start + chunk_frames, stop)
                chunk = np.asarray(values[chunk_start:chunk_stop], dtype=np.float64)
                value_sum += chunk.sum(axis=0)
                squared_sum += np.square(chunk).sum(axis=0)
                frame_count += chunk.shape[0]
        print(
            f"NFS-Fi normalization: {shard_index}/{len(by_shard)} training subjects",
            flush=True,
        )
    mean = value_sum / frame_count
    variance = np.maximum(squared_sum / frame_count - mean**2, 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return mean, std, frame_count, len(rows)


def save_statistics(
    manifest_path: str | Path,
    output_path: str | Path | None = None,
    *,
    processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
) -> Path:
    mean, std, frame_count, sample_count = compute_statistics(
        manifest_path, processed_root=processed_root
    )
    output = Path(output_path) if output_path else normalization_path_for_manifest(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        mean=mean.astype(np.float32),
        standard_deviation=std.astype(np.float32),
        frame_count=np.asarray(frame_count, dtype=np.int64),
        sample_count=np.asarray(sample_count, dtype=np.int64),
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_manifest": str(manifest_path),
                "training_frame_count": frame_count,
                "training_sample_count": sample_count,
                "feature_count": INPUT_SIZE,
                "normalization": "train_split_per_feature_standardization",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=DEFAULT_MANIFEST_DIR / "fold_test_group_36_37.csv",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    args = parser.parse_args()
    output = save_statistics(
        args.manifest, args.output, processed_root=args.processed_root
    )
    print(f"Saved NFS-Fi normalization to: {output}")


if __name__ == "__main__":
    main()
