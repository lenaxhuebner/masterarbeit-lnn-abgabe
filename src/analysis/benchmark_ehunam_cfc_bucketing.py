"""Benchmark CfC training batches with and without length bucketing."""

import argparse
import copy
import json
import time
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
import torch
from torch import nn

from src.data.ehunam.dataset import collate_ehunam_windows
from src.experiments.ehunam.run import (
    DEFAULT_DATASET_PATH,
    build_ehunam_model,
    load_ehunam_experiment_dataset,
)


DEFAULT_OUTPUT_PATH = Path(
    "results/ehunam/benchmarks/cfc_length_bucketing.json"
)


def random_batches(
    indices: list[int], batch_size: int, seed: int
) -> list[list[int]]:
    """Shuffle samples globally and split them into ordinary mini-batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(indices).tolist()
    return [
        shuffled[start : start + batch_size]
        for start in range(0, len(shuffled), batch_size)
    ]


def length_bucket_batches(
    indices: list[int],
    lengths: dict[int, int],
    batch_size: int,
    seed: int,
    bucket_size_multiplier: int = 10,
) -> list[list[int]]:
    """Create shuffled batches whose samples have similar sequence lengths.

    Samples are first shuffled, divided into larger random pools, and sorted
    only inside each pool. The resulting mini-batches are shuffled again. This
    avoids a globally length-sorted training epoch while reducing padding.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if bucket_size_multiplier < 1:
        raise ValueError("bucket_size_multiplier must be positive")
    if set(indices).difference(lengths):
        raise ValueError("lengths must contain every sample index")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(indices).tolist()
    pool_size = batch_size * bucket_size_multiplier
    batches: list[list[int]] = []
    for start in range(0, len(shuffled), pool_size):
        pool = shuffled[start : start + pool_size]
        pool.sort(key=lengths.__getitem__, reverse=True)
        batches.extend(
            pool[offset : offset + batch_size]
            for offset in range(0, len(pool), batch_size)
        )
    rng.shuffle(batches)
    return batches


def padding_fraction(
    batches: list[list[int]], lengths: dict[int, int]
) -> float:
    """Return the fraction of padded time positions across all batches."""
    real_steps = 0
    padded_steps = 0
    for batch in batches:
        batch_lengths = [lengths[index] for index in batch]
        real_steps += sum(batch_lengths)
        padded_steps += len(batch_lengths) * max(batch_lengths)
    return 1.0 - real_steps / padded_steps


def build_benchmark_model() -> nn.Module:
    """Build the dense CfC configuration used in the current pilot."""
    return build_ehunam_model(
        model_name="cfc",
        input_size=241,
        num_classes=6,
        hidden_size=27,
        num_layers=2,
        activation="relu",
        wiring_sparsity_level=0.2,
        ode_unfolds=6,
        cnn_channels=8,
        cnn_kernel_size=3,
        cfc_backbone_units=64,
        cfc_backbone_layers=1,
        encoder_name="mlp",
        encoder_hidden_size=32,
        encoder_output_size=32,
        encoder_dropout=0.0,
        encoder_activation="relu",
    )


def benchmark_batches(
    batches: list[list[int]],
    samples: dict[int, dict[str, torch.Tensor | str]],
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
) -> float:
    """Measure one training pass over preloaded samples."""
    model = build_benchmark_model().to(device)
    model.load_state_dict(initial_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=7e-4)
    loss_fn = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for indices in batches:
        batch = collate_ehunam_windows([samples[index] for index in indices])
        signals = batch["signals"].to(device)  # type: ignore[union-attr]
        delta_times = batch["delta_times"].to(device)  # type: ignore[union-attr]
        lengths = batch["length"].to(device)  # type: ignore[union-attr]
        labels = batch["label"].to(device)  # type: ignore[union-attr]
        optimizer.zero_grad()
        logits = model(signals, delta_times, lengths)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def run_benchmark(
    manifest_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    sample_count: int = 96,
    batch_size: int = 8,
    bucket_size_multiplier: int = 10,
    repeats: int = 3,
    seed: int = 42,
) -> dict[str, object]:
    """Compare both batching strategies on the same preloaded samples."""
    if sample_count < batch_size:
        raise ValueError("sample_count must be at least batch_size")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    torch.manual_seed(seed)
    bundle = load_ehunam_experiment_dataset(manifest_path, seed)
    candidates = np.asarray(bundle.train_indices, dtype=int)
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        candidates, size=min(sample_count, candidates.size), replace=False
    ).tolist()
    lengths = {
        index: int(bundle.dataset.rows[index]["frame_count"])  # type: ignore[attr-defined]
        for index in selected
    }
    # Loading is deliberately outside the timer: this benchmark isolates CfC
    # computation and padding rather than storage/cache performance.
    samples = {index: bundle.dataset[index] for index in selected}

    strategies = {
        "random": random_batches(selected, batch_size, seed),
        "length_bucketed": length_bucket_batches(
            selected,
            lengths,
            batch_size,
            seed,
            bucket_size_multiplier,
        ),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = build_benchmark_model()
    initial_state = copy.deepcopy(base_model.state_dict())
    del base_model

    # Ein nicht gewerteter Trainingsschritt initialisiert CUDA-Kontexte und
    # Bibliotheks-Kernel, damit diese einmaligen Kosten keine Strategie treffen.
    benchmark_batches(
        [strategies["random"][0]], samples, initial_state, device
    )

    timings = {name: [] for name in strategies}
    strategy_names = list(strategies)
    for repeat_index in range(repeats):
        # Die Reihenfolge wechselt, damit Temperatur- und Reihenfolgeeffekte
        # nicht systematisch nur eine der beiden Strategien betreffen.
        order = (
            strategy_names
            if repeat_index % 2 == 0
            else list(reversed(strategy_names))
        )
        for name in order:
            timings[name].append(
                benchmark_batches(
                    strategies[name], samples, initial_state, device
                )
            )

    measurements: dict[str, dict[str, float | int | list[float]]] = {}
    for name, batches in strategies.items():
        elapsed_values = timings[name]
        elapsed_median = median(elapsed_values)
        measurements[name] = {
            "elapsed_seconds_median": elapsed_median,
            "elapsed_seconds_mean": mean(elapsed_values),
            "elapsed_seconds_std": (
                stdev(elapsed_values) if len(elapsed_values) > 1 else 0.0
            ),
            "elapsed_seconds_runs": elapsed_values,
            "samples_per_second_median": len(selected) / elapsed_median,
            "padding_fraction": padding_fraction(batches, lengths),
            "batch_count": len(batches),
        }

    random_time = float(measurements["random"]["elapsed_seconds_median"])
    bucket_time = float(
        measurements["length_bucketed"]["elapsed_seconds_median"]
    )
    result: dict[str, object] = {
        "manifest_path": str(manifest_path),
        "device": str(device),
        "sample_count": len(selected),
        "batch_size": batch_size,
        "bucket_size_multiplier": bucket_size_multiplier,
        "repeats": repeats,
        "seed": seed,
        "measurements": measurements,
        "speedup": random_time / bucket_time,
        "all_samples_identical": all(
            sorted(index for batch in batches for index in batch) == sorted(selected)
            for batches in strategies.values()
        ),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sample-count", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bucket-size-multiplier", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_benchmark(
        args.manifest,
        args.output,
        sample_count=args.sample_count,
        batch_size=args.batch_size,
        bucket_size_multiplier=args.bucket_size_multiplier,
        repeats=args.repeats,
        seed=args.seed,
    )
    for name, values in result["measurements"].items():
        print(
            f"{name}: median {values['elapsed_seconds_median']:.2f} s, "
            f"padding={100 * values['padding_fraction']:.1f} %, "
            f"{values['samples_per_second_median']:.2f} samples/s"
        )
    print(f"Speedup: {result['speedup']:.2f}x")
    print(f"Saved benchmark to: {args.output}")


if __name__ == "__main__":
    main()
