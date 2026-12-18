"""Benchmark shuffled versus recording-grouped EHUNAM window loading."""

import argparse
import csv
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.ehunam.dataset import (
    DEFAULT_DATA_ROOT,
    DEFAULT_WINDOW_MANIFEST,
    EHUNAMWindowDataset,
    collate_ehunam_windows,
    read_window_rows,
)


DEFAULT_OUTPUT_PATH = Path("results/ehunam/benchmarks/dataset_loading.csv")
DEFAULT_DETAILS_PATH = Path("results/ehunam/benchmarks/dataset_loading.json")


class InstrumentedEHUNAMDataset(EHUNAMWindowDataset):
    """Count cache decisions without changing the production dataset behavior."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cache_hits = 0
        self.cache_misses = 0
        self.recording_preparations = 0

    def _prepare_recording(self, relative_path: str):
        self.recording_preparations += 1
        return super()._prepare_recording(relative_path)

    def _get_recording(self, relative_path: str):
        if relative_path in self._recording_cache:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        return super()._get_recording(relative_path)


def select_benchmark_indices(
    rows: list[dict[str, str]],
    *,
    split: str,
    max_files: int,
    windows_per_file: int,
    seed: int,
) -> dict[str, list[int]]:
    """Choose the same reproducible window subset for both access strategies."""
    if max_files < 1 or windows_per_file < 1:
        raise ValueError("max_files and windows_per_file must be positive")
    by_file: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] == split:
            by_file[row["relative_path"]].append(index)
    if not by_file:
        raise ValueError(f"No windows found for split {split}")

    rng = np.random.default_rng(seed)
    paths = np.asarray(sorted(by_file), dtype=object)
    selected_paths = rng.permutation(paths)[: min(max_files, paths.size)]
    selected: dict[str, list[int]] = {}
    for path in selected_paths:
        candidates = np.asarray(by_file[str(path)], dtype=np.int64)
        count = min(windows_per_file, candidates.size)
        selected[str(path)] = rng.permutation(candidates)[:count].tolist()
    return selected


def access_orders(
    selected: dict[str, list[int]], seed: int
) -> dict[str, list[int]]:
    """Build grouped and globally shuffled orders containing identical indices."""
    rng = np.random.default_rng(seed)
    paths = rng.permutation(np.asarray(list(selected), dtype=object))
    grouped = []
    for path in paths:
        grouped.extend(rng.permutation(selected[str(path)]).tolist())
    shuffled = rng.permutation(np.asarray(grouped, dtype=np.int64)).tolist()
    return {"grouped_by_recording": grouped, "fully_shuffled": shuffled}


def _current_rss_megabytes() -> float:
    """Read current resident memory on Linux without an additional dependency."""
    status_path = Path(f"/proc/{os.getpid()}/status")
    if not status_path.exists():
        return float("nan")
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    return float("nan")


def benchmark_order(
    manifest_path: str | Path,
    data_root: str | Path,
    order: list[int],
    *,
    strategy: str,
    batch_size: int,
    cache_size: int,
) -> dict[str, int | float | str]:
    """Load and collate one complete order while discarding finished batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset = InstrumentedEHUNAMDataset(
        manifest_path, data_root, cache_size=cache_size
    )
    peak_rss = _current_rss_megabytes()
    batch_count = 0
    start = time.perf_counter()
    for batch_start in range(0, len(order), batch_size):
        indices = order[batch_start : batch_start + batch_size]
        samples = [dataset[index] for index in indices]
        batch = collate_ehunam_windows(samples)
        # Zugriff auf die Formen stellt sicher, dass Padding tatsaechlich
        # ausgefuehrt wurde und nicht vom Interpreter wegoptimiert werden kann.
        _ = batch["signals"].shape
        batch_count += 1
        peak_rss = max(peak_rss, _current_rss_megabytes())
        del samples, batch
    elapsed = time.perf_counter() - start
    result: dict[str, int | float | str] = {
        "strategy": strategy,
        "sample_count": len(order),
        "batch_count": batch_count,
        "batch_size": batch_size,
        "cache_size": cache_size,
        "elapsed_seconds": elapsed,
        "samples_per_second": len(order) / elapsed,
        "batches_per_second": batch_count / elapsed,
        "cache_hits": dataset.cache_hits,
        "cache_misses": dataset.cache_misses,
        "recording_preparations": dataset.recording_preparations,
        "peak_rss_megabytes": peak_rss,
    }
    del dataset
    gc.collect()
    return result


def write_results(rows: list[dict[str, object]], path: str | Path) -> Path:
    """Write one comparable metrics row per access strategy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_benchmark(
    manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    details_path: str | Path = DEFAULT_DETAILS_PATH,
    *,
    split: str = "train",
    max_files: int = 4,
    windows_per_file: int = 4,
    batch_size: int = 4,
    cache_size: int = 1,
    seed: int = 42,
) -> tuple[list[dict[str, object]], Path, Path]:
    """Run both strategies on an identical subset and store their measurements."""
    rows = read_window_rows(manifest_path)
    selected = select_benchmark_indices(
        rows,
        split=split,
        max_files=max_files,
        windows_per_file=windows_per_file,
        seed=seed,
    )
    orders = access_orders(selected, seed)
    results = [
        benchmark_order(
            manifest_path,
            data_root,
            order,
            strategy=strategy,
            batch_size=batch_size,
            cache_size=cache_size,
        )
        for strategy, order in orders.items()
    ]
    output = write_results(results, output_path)
    details = Path(details_path)
    details.parent.mkdir(parents=True, exist_ok=True)
    details.write_text(
        json.dumps(
            {
                "split": split,
                "seed": seed,
                "selected_files": list(selected),
                "windows_per_selected_file": {
                    path: len(indices) for path, indices in selected.items()
                },
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results, output, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_WINDOW_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--details", type=Path, default=DEFAULT_DETAILS_PATH)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--max-files", type=int, default=4)
    parser.add_argument("--windows-per-file", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cache-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results, output, details = run_benchmark(
        args.manifest,
        args.data_root,
        args.output,
        args.details,
        split=args.split,
        max_files=args.max_files,
        windows_per_file=args.windows_per_file,
        batch_size=args.batch_size,
        cache_size=args.cache_size,
        seed=args.seed,
    )
    print(f"Saved benchmark metrics to: {output}")
    print(f"Saved benchmark details to: {details}")
    for result in results:
        print(
            f"{result['strategy']}: {result['elapsed_seconds']:.3f} s, "
            f"{result['samples_per_second']:.2f} samples/s, "
            f"recording preparations={result['recording_preparations']}, "
            f"cache hits={result['cache_hits']}"
        )


if __name__ == "__main__":
    main()
