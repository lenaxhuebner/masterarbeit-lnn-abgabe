"""Fit train-only per-feature Min-Max scaling for paper-compatible GJWiFi folds."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paper_preprocessing import DEFAULT_OUTPUT_ROOT as DEFAULT_SIGNAL_ROOT
from .paper_splitting import DEFAULT_OUTPUT_ROOT as DEFAULT_FOLD_ROOT
from .preprocessing import INPUT_SIZE
from .splitting import read_rows


DEFAULT_OUTPUT_ROOT = Path("data/processed/gjwifi/normalization/paper_6class_losocv")


def normalization_path_for_manifest(manifest_path: str | Path) -> Path:
    manifest = Path(manifest_path)
    environment = manifest.parent.name
    return DEFAULT_OUTPUT_ROOT / environment / f"{manifest.stem}_train_minmax.npz"


def save_minmax(
    manifest_path: str | Path,
    output_path: str | Path | None = None,
    *,
    processed_root: str | Path = DEFAULT_SIGNAL_ROOT,
) -> Path:
    rows = [row for row in read_rows(manifest_path) if row["split"] == "train"]
    if not rows:
        raise ValueError("GJWiFi fold has no training windows")
    recording_spans: dict[tuple[str, str], tuple[int, int]] = {}
    for row in rows:
        key = (row["signals_relative_path"], row["recording_id"])
        start, stop = int(row["frame_start"]), int(row["frame_stop"])
        if key in recording_spans:
            old_start, old_stop = recording_spans[key]
            start, stop = min(start, old_start), max(stop, old_stop)
        recording_spans[key] = (start, stop)
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (relative_path, _), span in recording_spans.items():
        spans[relative_path].append(span)
    minimum = np.full(INPUT_SIZE, np.inf, dtype=np.float64)
    maximum = np.full(INPUT_SIZE, -np.inf, dtype=np.float64)
    frame_count = 0
    for relative_path, ranges in sorted(spans.items()):
        values = np.load(
            Path(processed_root) / relative_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        for start, stop in ranges:
            chunk = np.asarray(values[start:stop], dtype=np.float32)
            minimum = np.minimum(minimum, chunk.min(axis=0))
            maximum = np.maximum(maximum, chunk.max(axis=0))
            frame_count += len(chunk)
    value_range = maximum - minimum
    value_range[value_range < 1e-6] = 1.0
    output = Path(output_path) if output_path else normalization_path_for_manifest(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        minimum=minimum.astype(np.float32),
        value_range=value_range.astype(np.float32),
        frame_count=np.asarray(frame_count),
        window_count=np.asarray(len(rows)),
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_manifest": str(manifest_path),
                "normalization": "train_split_per_feature_minmax",
                "training_unique_covered_frame_count": frame_count,
                "training_window_count": len(rows),
                "feature_count": INPUT_SIZE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="*")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_SIGNAL_ROOT)
    args = parser.parse_args()
    manifests = args.manifests or sorted(DEFAULT_FOLD_ROOT.glob("environment_*/*.csv"))
    for position, manifest in enumerate(manifests, 1):
        output = save_minmax(manifest, processed_root=args.processed_root)
        print(f"GJWiFi Min-Max: {position}/{len(manifests)} {output}", flush=True)


if __name__ == "__main__":
    main()
