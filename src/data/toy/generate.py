from pathlib import Path
import sys

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.data.toy.noise import add_gaussian_noise
from src.data.toy.sampling import irregular_time, regular_time
from src.data.toy.trajectories import CLASS_PARAMETERS, get_trajectory_params


# Neutrale Sensorstruktur mit sechs synthetischen Kanaelen.
CHANNEL_NAMES = np.array(
    ["sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6"],
    dtype="<U16",
)

SAMPLE_VARIATION_PARAMETERS = {
    "frequency_fraction": 0.10,
    "amplitude_fraction": 0.15,
    "trend_absolute": 0.03,
    "channel_offset_std": 0.10,
}


def compute_delta_times(times: np.ndarray) -> np.ndarray:
    """Compute time gaps between measurements with the same shape as times."""
    # Der erste Zeitschritt bekommt delta_t = 0, weil es keinen vorherigen Punkt gibt.
    delta_times = np.zeros_like(times)
    delta_times[..., 1:] = np.diff(times, axis=-1)
    return delta_times


def _generate_har_like_signal(
    t: np.ndarray,
    frequency: float,
    amplitude: float,
    trend: float,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Generate six HAR-like synthetic sensor channels."""
    n_channels = len(CHANNEL_NAMES)
    x = np.zeros((len(t), n_channels))

    # Achsenversatz simuliert, dass x/y/z nicht exakt dieselbe Bewegung messen.
    axis_phases = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])

    for axis_idx, phase in enumerate(axis_phases):
        # Erste Kanalgruppe: staerkere periodische Komponenten plus leichter Trend.
        primary_wave = np.sin(
            2 * np.pi * frequency * t + phase + phase_offset
        )
        primary_harmonic = 0.15 * np.sin(
            4 * np.pi * frequency * t + phase / 2 + 2 * phase_offset
        )
        primary_offset = 0.35 if axis_idx == 2 else 0.0
        x[:, axis_idx] = (
            amplitude * (primary_wave + primary_harmonic)
            + trend * t
            + primary_offset
        )

        # Zweite Kanalgruppe: kleinere, phasenverschobene periodische Komponenten.
        secondary_idx = axis_idx + 3
        secondary_wave = np.cos(
            2 * np.pi * frequency * t
            + phase
            + np.pi / 6
            + phase_offset
        )
        secondary_harmonic = 0.1 * np.sin(
            6 * np.pi * frequency * t + phase + 3 * phase_offset
        )
        x[:, secondary_idx] = (
            0.55
            * amplitude
            * (secondary_wave + secondary_harmonic)
            + 0.4 * trend * t
        )

    return x


def generate_multichannel_sample(
    class_id: int,
    seq_len: int = 100,
    noise_std: float = 0.1,
    sampling_mode: str = "irregular",
    duration_seconds: float = 3.0,
    sample_variation: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate one HAR-like multichannel time-series sample for a class."""
    # Ungueltige Parameter frueh abfangen, damit spaetere Fehler klarer sind.
    if seq_len <= 0:
        raise ValueError("seq_len must be greater than 0")

    # Wenn kein Generator uebergeben wird, wird ein neuer Zufallsgenerator genutzt.
    # Beim Datensatz-Generator wird derselbe Generator weitergereicht, damit seed
    # reproduzierbare Ergebnisse erzeugt.
    rng = np.random.default_rng() if rng is None else rng

    valid_sampling_modes = {
        "irregular",
        "irregular_fixed_duration",
        "regular_fixed_duration",
        "strong_irregular",
        "strong_irregular_fixed_duration",
    }
    if sampling_mode not in valid_sampling_modes:
        raise ValueError(
            "sampling_mode must be 'irregular', 'irregular_fixed_duration', "
            "'regular_fixed_duration', 'strong_irregular', or "
            "'strong_irregular_fixed_duration'"
        )

    if sampling_mode == "regular_fixed_duration":
        # Alle Samples verwenden dieselben gleichmaessigen Messzeitpunkte.
        t = regular_time(seq_len=seq_len, duration_seconds=duration_seconds)
    else:
        # Der Modus wird auf die zwei unabhaengigen Entscheidungen abgebildet:
        # moderate/strong bestimmt die Verteilung der Zeitabstaende,
        # fixed_duration bestimmt feste Dauer statt fester Messpunktzahl.
        strength = "strong" if sampling_mode.startswith("strong_") else "moderate"
        uses_fixed_duration = sampling_mode.endswith("_fixed_duration")
        t = irregular_time(
            seq_len=None if uses_fixed_duration else seq_len,
            duration_seconds=duration_seconds if uses_fixed_duration else None,
            strength=strength,
            rng=rng,
        )
    params = get_trajectory_params(class_id)

    # Die Klassenparameter bestimmen das Grundverhalten des Signals.
    frequency = params["frequency"]
    amplitude = params["amplitude"]
    trend = params["trend"]
    phase_offset = 0.0
    channel_offsets = np.zeros(len(CHANNEL_NAMES))

    if sample_variation:
        # Jedes Window bleibt derselben Klasse zugeordnet, unterscheidet sich
        # aber leicht von anderen Beispielen dieser Klasse.
        frequency *= rng.uniform(
            1 - SAMPLE_VARIATION_PARAMETERS["frequency_fraction"],
            1 + SAMPLE_VARIATION_PARAMETERS["frequency_fraction"],
        )
        amplitude *= rng.uniform(
            1 - SAMPLE_VARIATION_PARAMETERS["amplitude_fraction"],
            1 + SAMPLE_VARIATION_PARAMETERS["amplitude_fraction"],
        )
        trend += rng.uniform(
            -SAMPLE_VARIATION_PARAMETERS["trend_absolute"],
            SAMPLE_VARIATION_PARAMETERS["trend_absolute"],
        )
        # Bei frequency = 0 (standing) haette eine Phase keine Wirkung.
        if frequency > 0:
            phase_offset = rng.uniform(0, 2 * np.pi)
        channel_offsets = rng.normal(
            0,
            SAMPLE_VARIATION_PARAMETERS["channel_offset_std"],
            size=len(CHANNEL_NAMES),
        )

    # Erzeugt sechs synthetische, korrelierte, aber nicht identische Kanaele.
    x = _generate_har_like_signal(
        t,
        frequency,
        amplitude,
        trend,
        phase_offset=phase_offset,
    )
    x += channel_offsets

    # Unabhaengiges Messrauschen wird nach der signalweiten Variation addiert.
    x = add_gaussian_noise(x, noise_std, rng=rng)
    return t, x, class_id


def _build_labels(
    n_samples: int,
    n_classes: int,
    balanced: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    if balanced:
        # Erzeugt moeglichst gleich viele Samples pro Klasse.
        # Beispiel: 12 Samples und 6 Klassen -> jede Klasse kommt 2-mal vor.
        labels = np.arange(n_samples) % n_classes
        rng.shuffle(labels)
        return labels

    # Alternative: komplett zufaellige Labels, dadurch nicht garantiert balanciert.
    return rng.integers(0, n_classes, size=n_samples)


def generate_dataset(
    n_samples: int = 600,
    n_classes: int = 6,
    seq_len: int = 100,
    noise_std: float = 0.1,
    sampling_mode: str = "irregular",
    duration_seconds: float = 3.0,
    sample_variation: bool = False,
    seed: int | None = None,
    balanced: bool = True,
) -> dict[str, np.ndarray]:
    """Generate a complete HAR-like toy dataset.

    Returns a dictionary with:
    - times: padded irregular timestamps, shape (n_samples, max_seq_len)
    - delta_times: padded time gaps, shape (n_samples, max_seq_len)
    - signals: padded sensor values, shape (n_samples, max_seq_len, 6)
    - lengths: number of real measurements per sample, shape (n_samples,)
    - labels: activity IDs, shape (n_samples,)
    - channel_names: names of the six sensor channels
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be greater than 0")
    if n_classes <= 0:
        raise ValueError("n_classes must be greater than 0")
    if n_classes > len(CLASS_PARAMETERS):
        raise ValueError(f"n_classes must be at most {len(CLASS_PARAMETERS)}")
    if noise_std < 0:
        raise ValueError("noise_std must be greater than or equal to 0")
    valid_sampling_modes = {
        "irregular",
        "irregular_fixed_duration",
        "regular_fixed_duration",
        "strong_irregular",
        "strong_irregular_fixed_duration",
    }
    if sampling_mode not in valid_sampling_modes:
        raise ValueError(f"sampling_mode must be one of {sorted(valid_sampling_modes)}")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")

    # Ein gesetzter seed macht den gesamten Datensatz reproduzierbar.
    rng = np.random.default_rng(seed)
    labels = _build_labels(n_samples, n_classes, balanced, rng)

    # Zuerst werden Listen verwendet, weil jedes 3-Sekunden-Signal eine andere
    # Anzahl von Messpunkten und damit zunaechst eine andere Array-Laenge hat.
    sample_times: list[np.ndarray] = []
    sample_signals: list[np.ndarray] = []

    for sample_idx, class_id in enumerate(labels):
        t, x, _ = generate_multichannel_sample(
            class_id=int(class_id),
            seq_len=seq_len,
            noise_std=noise_std,
            sampling_mode=sampling_mode,
            duration_seconds=duration_seconds,
            sample_variation=sample_variation,
            rng=rng,
        )
        sample_times.append(t)
        sample_signals.append(x)

    # lengths speichert fuer jedes Signal die Zahl der tatsaechlichen Messpunkte.
    # Die laengste Sequenz bestimmt anschliessend die gemeinsame Array-Breite.
    lengths = np.asarray([len(t) for t in sample_times], dtype=np.int64)
    max_seq_len = int(lengths.max())

    # Variable Sequenzen werden rechts aufgefuellt, damit sie gemeinsam in
    # numerischen Arrays und Batches liegen koennen. `lengths` markiert, welche
    # Eintraege echte Messungen sind.
    times = np.zeros((n_samples, max_seq_len))
    signals = np.zeros((n_samples, max_seq_len, len(CHANNEL_NAMES)))
    for sample_idx, (t, x) in enumerate(zip(sample_times, sample_signals)):
        length = len(t)
        times[sample_idx, :length] = t
        signals[sample_idx, :length] = x

        # Nach dem echten Ende wird der letzte Wert wiederholt. Dadurch entstehen
        # keine kuenstlichen Spruenge im gespeicherten Array. Die Modelle erkennen
        # anhand von lengths, dass diese Positionen nicht verarbeitet werden.
        times[sample_idx, length:] = t[-1]
        signals[sample_idx, length:] = x[-1]

    return {
        "times": times,
        "delta_times": compute_delta_times(times),
        "signals": signals,
        "lengths": lengths,
        "labels": labels,
        "channel_names": CHANNEL_NAMES,
        "sampling_mode": np.array(sampling_mode),
        "noise_std": np.array(noise_std),
        "sample_variation": np.array(sample_variation),
        "frequency_variation_fraction": np.array(
            SAMPLE_VARIATION_PARAMETERS["frequency_fraction"]
            if sample_variation
            else 0.0
        ),
        "amplitude_variation_fraction": np.array(
            SAMPLE_VARIATION_PARAMETERS["amplitude_fraction"]
            if sample_variation
            else 0.0
        ),
        "trend_variation_absolute": np.array(
            SAMPLE_VARIATION_PARAMETERS["trend_absolute"]
            if sample_variation
            else 0.0
        ),
        "channel_offset_std": np.array(
            SAMPLE_VARIATION_PARAMETERS["channel_offset_std"]
            if sample_variation
            else 0.0
        ),
        "generation_seed": np.array(seed if seed is not None else -1),
        "balanced": np.array(balanced),
        "duration_seconds": np.array(
            duration_seconds
            if sampling_mode
            in {
                "irregular_fixed_duration",
                "regular_fixed_duration",
                "strong_irregular_fixed_duration",
            }
            else np.nan
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sampling-mode",
        choices=(
            "irregular",
            "irregular_fixed_duration",
            "regular_fixed_duration",
            "strong_irregular",
            "strong_irregular_fixed_duration",
        ),
        default="irregular",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=3.0,
        help="Duration used by the fixed-duration sampling modes.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help=(
            "Number of points. Defaults to 45 for regular_fixed_duration "
            "and 100 for the other modes."
        ),
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.1,
        help="Standard deviation of the Gaussian sensor noise.",
    )
    parser.add_argument(
        "--sample-variation",
        action="store_true",
        help="Vary frequency, amplitude, trend, phase, and channel offsets per sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for the complete dataset generation.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .npz path. Defaults depend on the sampling mode.",
    )
    args = parser.parse_args()

    # Beispielaufruf: erzeugt den Standarddatensatz mit festem seed.
    if args.seq_len is not None:
        seq_len = args.seq_len
    elif args.sampling_mode == "regular_fixed_duration":
        seq_len = 45
    else:
        seq_len = 100
    dataset = generate_dataset(
        seed=args.seed,
        seq_len=seq_len,
        sampling_mode=args.sampling_mode,
        duration_seconds=args.duration_seconds,
        noise_std=args.noise_std,
        sample_variation=args.sample_variation,
    )

    output_dir = Path("data/processed/toy")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output is None:
        if args.sampling_mode == "strong_irregular":
            filename = "toy_dataset_strong_irregular.npz"
        elif args.sampling_mode == "regular_fixed_duration":
            duration_tag = f"{args.duration_seconds:g}".replace(".", "p")
            filename = f"toy_dataset_regular_{duration_tag}s.npz"
        elif args.sampling_mode == "irregular_fixed_duration":
            duration_tag = f"{args.duration_seconds:g}".replace(".", "p")
            filename = f"toy_dataset_irregular_{duration_tag}s.npz"
        elif args.sampling_mode == "strong_irregular_fixed_duration":
            duration_tag = f"{args.duration_seconds:g}".replace(".", "p")
            filename = f"toy_dataset_strong_irregular_{duration_tag}s.npz"
        else:
            filename = "toy_dataset.npz"

        if args.sample_variation:
            filename = filename.replace(".npz", "_variable.npz")
        if args.noise_std != 0.1:
            noise_tag = f"{args.noise_std:g}".replace(".", "p")
            filename = filename.replace(".npz", f"_noise{noise_tag}.npz")
        output_path = output_dir / filename
    else:
        output_path = Path(args.output)

    # Speichert getrennte Arrays, damit spaeter kein allow_pickle=True noetig ist.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **dataset)

    print(f"Datensatz gespeichert unter: {output_path}")
    print(f"Sampling mode: {args.sampling_mode}")
    print(f"Noise standard deviation: {args.noise_std}")
    print(f"Sample variation: {args.sample_variation}")
    print(f"Generation seed: {args.seed}")
    print(f"Anzahl Samples: {len(dataset['labels'])}")
    print(f"Signals Shape: {dataset['signals'].shape}")
    print(
        "Echte Messpunkte pro Signal: "
        f"{dataset['lengths'].min()} bis {dataset['lengths'].max()}"
    )
    print(f"Channels: {', '.join(dataset['channel_names'])}")
