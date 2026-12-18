"""Generate sine-wave classes with different frequencies and irregular sampling."""

from pathlib import Path
import argparse
import sys

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.data.toy.generate import compute_delta_times
from src.data.toy.sampling import irregular_time, sweep_irregular_time


CLASS_FREQUENCIES_HZ = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
CHANNEL_NAMES = np.array(["sine"], dtype="<U16")


def _frequency_class_names(frequencies_hz: np.ndarray) -> np.ndarray:
    return np.asarray(
        [f"{frequency:g}_hz" for frequency in frequencies_hz],
        dtype="<U16",
    )


def generate_frequency_dataset(
    n_samples: int = 600,
    duration_seconds: float = 3.0,
    amplitude: float = 1.0,
    frequencies_hz: np.ndarray = CLASS_FREQUENCIES_HZ,
    sampling_strength: str = "strong",
    sampling_level: int | None = None,
    noise_std: float = 0.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate balanced sine classes sampled at independent irregular times."""
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    if n_samples <= 0:
        raise ValueError("n_samples must be greater than 0")
    if frequencies_hz.ndim != 1 or len(frequencies_hz) < 2:
        raise ValueError("frequencies_hz must contain at least two frequencies")
    if np.any(frequencies_hz <= 0) or len(np.unique(frequencies_hz)) != len(
        frequencies_hz
    ):
        raise ValueError("frequencies_hz must contain unique positive values")
    if n_samples % len(frequencies_hz) != 0:
        raise ValueError("n_samples must be divisible by the number of classes")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")
    if amplitude <= 0:
        raise ValueError("amplitude must be greater than 0")
    if noise_std < 0:
        raise ValueError("noise_std must be greater than or equal to 0")
    if sampling_level is not None and sampling_level not in range(10):
        raise ValueError("sampling_level must be between 0 and 9")

    rng = np.random.default_rng(seed)
    labels = np.tile(
        np.arange(len(frequencies_hz), dtype=np.int64),
        n_samples // len(frequencies_hz),
    )
    rng.shuffle(labels)

    sample_times: list[np.ndarray] = []
    sample_signals: list[np.ndarray] = []
    for class_id in labels:
        # Jeder Verlauf bekommt unabhaengige Messzeitpunkte. Die verwendete
        # Sampling-Verteilung ist fuer alle Frequenzklassen identisch.
        if sampling_level is None:
            times = irregular_time(
                duration_seconds=duration_seconds,
                strength=sampling_strength,
                rng=rng,
            )
        else:
            times = sweep_irregular_time(
                duration_seconds=duration_seconds,
                level=sampling_level,
                rng=rng,
            )
        frequency = frequencies_hz[class_id]
        signal = amplitude * np.sin(2.0 * np.pi * frequency * times)
        if noise_std > 0:
            signal += rng.normal(0.0, noise_std, size=signal.shape)

        sample_times.append(times)
        sample_signals.append(signal[:, np.newaxis])

    lengths = np.asarray([len(times) for times in sample_times], dtype=np.int64)
    max_seq_len = int(lengths.max())
    times = np.zeros((n_samples, max_seq_len), dtype=float)
    signals = np.zeros((n_samples, max_seq_len, 1), dtype=float)

    for sample_idx, (sample_time, sample_signal) in enumerate(
        zip(sample_times, sample_signals)
    ):
        length = len(sample_time)
        times[sample_idx, :length] = sample_time
        signals[sample_idx, :length] = sample_signal

        # Wiederholen des letzten gueltigen Werts verhindert einen kuenstlichen
        # Sprung im Padding; lengths grenzt das Padding beim Modell wieder aus.
        times[sample_idx, length:] = sample_time[-1]
        signals[sample_idx, length:] = sample_signal[-1]

    return {
        "times": times,
        "delta_times": compute_delta_times(times),
        "signals": signals,
        "lengths": lengths,
        "labels": labels,
        "channel_names": CHANNEL_NAMES,
        "class_names": _frequency_class_names(frequencies_hz),
        "class_frequencies_hz": frequencies_hz,
        "amplitude": np.array(amplitude),
        "duration_seconds": np.array(duration_seconds),
        "sampling_mode": np.array(
            f"{sampling_strength}_irregular_fixed_duration_frequency"
            if sampling_level is None
            else "controlled_irregular_fixed_duration_frequency"
        ),
        "sampling_strength": np.array(sampling_strength),
        "sampling_level": np.array(-1 if sampling_level is None else sampling_level),
        "noise_std": np.array(noise_std),
        "generation_seed": np.array(seed),
        "balanced": np.array(True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate irregularly sampled sine-frequency classes."
    )
    parser.add_argument("--n-samples", type=int, default=600)
    parser.add_argument("--duration-seconds", type=float, default=3.0)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument(
        "--frequencies-hz",
        type=float,
        nargs="+",
        default=CLASS_FREQUENCIES_HZ.tolist(),
    )
    parser.add_argument(
        "--sampling-strength",
        choices=("moderate", "strong", "extreme"),
        default="strong",
    )
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument(
        "--sampling-level",
        type=int,
        choices=range(10),
        default=None,
        help=(
            "Use controlled sweep level 0-9. Level 0 is regular; higher "
            "levels draw increasingly variable Beta-distributed gaps."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/toy/frequency/"
            "toy_dataset_sine_frequency_strong_irregular_3s.npz"
        ),
    )
    args = parser.parse_args()

    dataset = generate_frequency_dataset(
        n_samples=args.n_samples,
        duration_seconds=args.duration_seconds,
        amplitude=args.amplitude,
        frequencies_hz=np.asarray(args.frequencies_hz),
        sampling_strength=args.sampling_strength,
        sampling_level=args.sampling_level,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **dataset)

    print(f"Datensatz gespeichert unter: {args.output}")
    print(f"Signals Shape: {dataset['signals'].shape}")
    print(f"Frequenzen: {', '.join(dataset['class_names'])}")
    print(f"Amplitude: {float(dataset['amplitude']):g}")
    print(f"Dauer: {float(dataset['duration_seconds']):g} s")
    print(
        "Echte Messpunkte pro Signal: "
        f"{dataset['lengths'].min()} bis {dataset['lengths'].max()}"
    )


if __name__ == "__main__":
    main()
