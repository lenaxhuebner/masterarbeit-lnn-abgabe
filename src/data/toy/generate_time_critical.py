"""Generate a control dataset whose classes differ only in elapsed time."""

from pathlib import Path
import argparse
import sys

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.data.toy.generate import CHANNEL_NAMES, compute_delta_times


CLASS_NAMES = np.array(
    [
        "very_fast",
        "fast",
        "moderately_fast",
        "moderately_slow",
        "slow",
        "very_slow",
    ],
    dtype="<U32",
)

# Kleine delta_t bedeuten, dass dieselbe Bewegung in weniger Zeit durchlaufen wird.
CLASS_MEAN_DELTA_TIMES = np.array([0.025, 0.035, 0.050, 0.071, 0.100, 0.140])


def make_group_split_assignments(
    group_ids: np.ndarray,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Assign complete paired signal groups to train, validation, or test."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction must be below 1")

    unique_groups = np.unique(group_ids)
    shuffled_groups = np.random.default_rng(seed).permutation(unique_groups)
    train_end = int(len(unique_groups) * train_fraction)
    validation_end = train_end + int(len(unique_groups) * validation_fraction)
    train_groups = shuffled_groups[:train_end]
    validation_groups = shuffled_groups[train_end:validation_end]

    assignments = np.full(len(group_ids), "test", dtype="<U10")
    assignments[np.isin(group_ids, train_groups)] = "train"
    assignments[np.isin(group_ids, validation_groups)] = "validation"
    return assignments


def _generate_base_signal(
    seq_len: int,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create one normalized six-channel movement independent of elapsed time."""
    progress = np.linspace(0.0, 2.0 * np.pi, seq_len)
    phase_offset = rng.uniform(0.0, 2.0 * np.pi)
    phase = progress + phase_offset

    signal = np.column_stack(
        (
            np.sin(phase),
            np.cos(phase),
            0.75 * np.sin(2.0 * phase + 0.25),
            0.60 * np.cos(phase + np.pi / 6.0),
            0.45 * np.sin(3.0 * phase - 0.20),
            0.35 * np.cos(2.0 * phase + 0.40),
        )
    )
    signal *= rng.uniform(0.85, 1.15, size=len(CHANNEL_NAMES))
    signal += rng.normal(0.0, 0.08, size=len(CHANNEL_NAMES))
    signal += rng.normal(0.0, noise_std, size=signal.shape)
    return signal


def _apply_weak_signal_cue(
    base_signal: np.ndarray,
    class_id: int,
    cue_strength: float,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add a small, overlapping class cue to the shared base movement."""
    if cue_strength == 0.0:
        return base_signal.copy()

    # Schnelle und langsame Klassen veraendern die Kanalverhaeltnisse leicht in
    # entgegengesetzte Richtungen. Die zufaellige Grundamplitude bleibt groesser
    # als dieser Effekt, damit die Klassen anhand der Werte nicht trivial sind.
    class_position = np.linspace(-1.0, 1.0, len(CLASS_NAMES))[class_id]
    channel_directions = np.array([1.0, -0.7, 0.5, -0.4, 0.8, -0.6])
    scales = 1.0 + cue_strength * class_position * channel_directions
    signal = base_signal * scales

    # Kleine unabhaengige Messabweichungen verhindern exakt identische Kopien.
    signal += rng.normal(0.0, 0.25 * noise_std, size=signal.shape)
    return signal


def generate_time_critical_dataset(
    n_samples: int = 600,
    seq_len: int = 60,
    noise_std: float = 0.05,
    temporal_jitter_fraction: float = 0.08,
    signal_cue_strength: float = 0.0,
    split_seed: int = 42,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate paired signals whose primary class cue is elapsed time.

    With signal_cue_strength=0, all class variants contain exactly the same
    sensor values. Positive values add weak class-dependent channel changes,
    while delta_t remains the dominant cue.
    """
    n_classes = len(CLASS_NAMES)
    if n_samples <= 0 or n_samples % n_classes != 0:
        raise ValueError(f"n_samples must be a positive multiple of {n_classes}")
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if noise_std < 0:
        raise ValueError("noise_std must be greater than or equal to 0")
    if not 0.0 <= temporal_jitter_fraction < 1.0:
        raise ValueError("temporal_jitter_fraction must be in [0, 1)")
    if not 0.0 <= signal_cue_strength <= 0.25:
        raise ValueError("signal_cue_strength must be in [0, 0.25]")

    rng = np.random.default_rng(seed)
    n_groups = n_samples // n_classes
    signals = []
    times = []
    labels = []
    signal_group_ids = []

    for group_id in range(n_groups):
        # Diese Sensorwerte werden fuer alle Geschwindigkeitsklassen kopiert.
        base_signal = _generate_base_signal(seq_len, noise_std, rng)
        for class_id, mean_delta_t in enumerate(CLASS_MEAN_DELTA_TIMES):
            lower = mean_delta_t * (1.0 - temporal_jitter_fraction)
            upper = mean_delta_t * (1.0 + temporal_jitter_fraction)
            intervals = rng.uniform(lower, upper, size=seq_len - 1)
            sample_times = np.concatenate(([0.0], np.cumsum(intervals)))

            signals.append(
                _apply_weak_signal_cue(
                    base_signal,
                    class_id,
                    signal_cue_strength,
                    noise_std,
                    rng,
                )
            )
            times.append(sample_times)
            labels.append(class_id)
            signal_group_ids.append(group_id)

    # Die gespeicherte Reihenfolge soll weder Klasse noch Signalgruppe verraten.
    permutation = rng.permutation(n_samples)
    times_array = np.asarray(times)[permutation]
    signals_array = np.asarray(signals)[permutation]
    labels_array = np.asarray(labels, dtype=np.int64)[permutation]
    group_ids_array = np.asarray(signal_group_ids, dtype=np.int64)[permutation]
    split_assignments = make_group_split_assignments(
        group_ids_array,
        seed=split_seed,
    )

    return {
        "times": times_array,
        "delta_times": compute_delta_times(times_array),
        "signals": signals_array,
        "lengths": np.full(n_samples, seq_len, dtype=np.int64),
        "labels": labels_array,
        "channel_names": CHANNEL_NAMES,
        "class_names": CLASS_NAMES,
        "signal_group_ids": group_ids_array,
        "split_assignments": split_assignments,
        "train_indices": np.flatnonzero(split_assignments == "train"),
        "validation_indices": np.flatnonzero(
            split_assignments == "validation"
        ),
        "test_indices": np.flatnonzero(split_assignments == "test"),
        "split_seed": np.array(split_seed),
        "generation_seed": np.array(seed),
        "train_fraction": np.array(0.70),
        "validation_fraction": np.array(0.15),
        "sampling_mode": np.array(
            "time_critical_weak_signal_cues"
            if signal_cue_strength > 0.0
            else "time_critical"
        ),
        "noise_std": np.array(noise_std),
        "class_mean_delta_times": CLASS_MEAN_DELTA_TIMES,
        "temporal_jitter_fraction": np.array(temporal_jitter_fraction),
        "signal_cue_strength": np.array(signal_cue_strength),
        "paired_signal_design": np.array(signal_cue_strength == 0.0),
        "paired_base_signal_design": np.array(True),
        "duration_seconds": np.array(np.nan),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a dataset whose labels depend only on delta_t."
    )
    parser.add_argument("--n-samples", type=int, default=600)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--temporal-jitter-fraction", type=float, default=0.08)
    parser.add_argument("--signal-cue-strength", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    dataset = generate_time_critical_dataset(
        n_samples=args.n_samples,
        seq_len=args.seq_len,
        noise_std=args.noise_std,
        temporal_jitter_fraction=args.temporal_jitter_fraction,
        signal_cue_strength=args.signal_cue_strength,
        split_seed=args.split_seed,
        seed=args.seed,
    )
    output_path = args.output or Path(
        "data/processed/toy/time_critical/"
        "toy_dataset_time_critical_weak_signal_cues.npz"
        if args.signal_cue_strength > 0.0
        else "data/processed/toy/time_critical/toy_dataset_time_critical.npz"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **dataset)

    durations = dataset["times"][:, -1]
    print(f"Datensatz gespeichert unter: {output_path}")
    print(f"Signals Shape: {dataset['signals'].shape}")
    print(f"Klassen: {', '.join(dataset['class_names'])}")
    print(f"Signal cue strength: {args.signal_cue_strength}")
    print(
        "Split sizes: "
        f"train={len(dataset['train_indices'])}, "
        f"validation={len(dataset['validation_indices'])}, "
        f"test={len(dataset['test_indices'])}"
    )
    print(
        "Gesamtdauer je Klasse (Mittelwert): "
        + ", ".join(
            f"{durations[dataset['labels'] == class_id].mean():.3f} s"
            for class_id in range(len(CLASS_NAMES))
        )
    )


if __name__ == "__main__":
    main()
