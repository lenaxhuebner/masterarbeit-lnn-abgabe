import argparse
from pathlib import Path

import numpy as np


DEFAULT_INPUT = Path("data/processed/toy/toy_dataset.npz")
DEFAULT_OUTPUT = Path("data/processed/toy/toy_dataset_interpolated.npz")


def interpolate_dataset(
    input_path: str | Path = DEFAULT_INPUT,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> dict[str, np.ndarray]:
    """Resample every toy dataset sequence to a regular time grid."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {input_path}. "
            "Run src/data/toy/generate.py first."
        )

    dataset = np.load(input_path)
    times = dataset["times"]
    signals = dataset["signals"]
    labels = dataset["labels"]
    channel_names = dataset["channel_names"]
    sampling_mode = (
        dataset["sampling_mode"]
        if "sampling_mode" in dataset.files
        else np.array("irregular")
    )
    lengths = (
        dataset["lengths"]
        if "lengths" in dataset.files
        else np.full(signals.shape[0], signals.shape[1], dtype=np.int64)
    )

    interpolated_times = np.zeros_like(times)
    interpolated_signals = np.zeros_like(signals)

    for sample_idx in range(signals.shape[0]):
        length = int(lengths[sample_idx])
        original_times = times[sample_idx, :length]
        original_signals = signals[sample_idx, :length]
        regular_times = np.linspace(
            original_times[0],
            original_times[-1],
            num=length,
        )
        interpolated_times[sample_idx, :length] = regular_times
        interpolated_times[sample_idx, length:] = regular_times[-1]

        for channel_idx in range(signals.shape[2]):
            interpolated_signals[sample_idx, :length, channel_idx] = np.interp(
                regular_times,
                original_times,
                original_signals[:, channel_idx],
            )
            interpolated_signals[sample_idx, length:, channel_idx] = (
                interpolated_signals[sample_idx, length - 1, channel_idx]
            )

    interpolated_delta_times = np.zeros_like(interpolated_times)
    interpolated_delta_times[:, 1:] = np.diff(interpolated_times, axis=1)

    interpolated_dataset = {
        "times": interpolated_times,
        "delta_times": interpolated_delta_times,
        "signals": interpolated_signals,
        "lengths": lengths,
        "labels": labels,
        "channel_names": channel_names,
        "sampling_mode": sampling_mode,
    }
    if "duration_seconds" in dataset.files:
        interpolated_dataset["duration_seconds"] = dataset["duration_seconds"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **interpolated_dataset)
    return interpolated_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Resample Toy sequences to a regular time grid.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input dataset in NPZ format")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output dataset in NPZ format")
    args = parser.parse_args()
    result = interpolate_dataset(args.input, args.output)
    print(f"Interpolierter Datensatz gespeichert unter: {args.output}")
    print(f"Anzahl Samples: {len(result['labels'])}")
    print(f"Signals Shape: {result['signals'].shape}")


if __name__ == "__main__":
    main()
