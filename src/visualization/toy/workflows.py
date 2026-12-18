"""Workflows that create related groups of dataset figures."""

from pathlib import Path

import numpy as np

from src.data.toy.generate import CHANNEL_NAMES, generate_dataset
from .class_plots import plot_class_examples, plot_delta_times
from ..common import (
    CLASS_EXAMPLES_PATH,
    DATASET_PATH,
    DELTA_TIMES_PATH,
    FIXED_DURATION_COMPARISON_PATH,
    INTERPOLATION_EXAMPLE_PATH,
    IRREGULARITY_COMPARISON_PATH,
    MODERATE_3S_CLASS_EXAMPLES_PATH,
    MODERATE_3S_DATASET_PATH,
    MODERATE_3S_DELTA_TIMES_PATH,
    MODERATE_3S_VARIABLE_NOISE0P3_DATASET_PATH,
    MODERATE_3S_VARIABLE_NOISE0P3_PATH,
    REGULAR_3S_CLASS_EXAMPLES_PATH,
    REGULAR_3S_DATASET_PATH,
    RUNNING_SIGNAL_COMPARISON_PATH,
    SAMPLING_COMPARISON_PATH,
    STRONG_3S_CLASS_EXAMPLES_PATH,
    STRONG_3S_DATASET_PATH,
    STRONG_3S_DELTA_TIMES_PATH,
    STRONG_CLASS_EXAMPLES_PATH,
    STRONG_DELTA_TIMES_PATH,
)
from .interpolation_plots import plot_interpolation_example
from .sampling_plots import (
    _load_variable_length_dataset,
    plot_fixed_duration_comparison,
    plot_irregularity_comparison,
    plot_running_signal_comparison,
    plot_sampling_comparison,
)


def load_or_generate_dataset(
    dataset_path: Path = DATASET_PATH,
) -> dict[str, np.ndarray]:
    """Load the generated dataset, or create it if it does not exist yet."""
    required_keys = {
        "times",
        "delta_times",
        "signals",
        "labels",
        "channel_names",
    }

    # Wenn der Datensatz schon im neuen Format gespeichert wurde, verwenden wir ihn.
    if dataset_path.exists():
        dataset = np.load(dataset_path)
        expected_channels = np.asarray(CHANNEL_NAMES).astype(str)
        stored_channels = np.asarray(dataset["channel_names"]).astype(str)
        if required_keys.issubset(dataset.files) and np.array_equal(
            stored_channels,
            expected_channels,
        ):
            return {key: dataset[key] for key in required_keys}

    # Fallback fuer frische oder alte Projekte: neuen HAR-naeheren Datensatz erzeugen.
    dataset = generate_dataset(seed=42)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dataset_path, **dataset)
    return dataset


def plot_fixed_duration_datasets() -> None:
    """Create class plots for all 3-second datasets and irregularity comparison."""
    regular = _load_variable_length_dataset(REGULAR_3S_DATASET_PATH)
    moderate = _load_variable_length_dataset(MODERATE_3S_DATASET_PATH)
    moderate_variable = _load_variable_length_dataset(
        MODERATE_3S_VARIABLE_NOISE0P3_DATASET_PATH
    )
    strong = _load_variable_length_dataset(STRONG_3S_DATASET_PATH)

    # Dieselbe Funktion und dasselbe Layout wie bei den bisherigen Klassenplots.
    plot_class_examples(
        regular["times"],
        regular["signals"],
        regular["labels"],
        regular["channel_names"],
        output_path=REGULAR_3S_CLASS_EXAMPLES_PATH,
        lengths=regular["lengths"],
        title="Toy-Datensatz: regular (3 Sekunden)",
    )
    plot_class_examples(
        moderate["times"],
        moderate["signals"],
        moderate["labels"],
        moderate["channel_names"],
        output_path=MODERATE_3S_CLASS_EXAMPLES_PATH,
        lengths=moderate["lengths"],
        title="Toy-Datensatz: irregular (3 Sekunden)",
    )
    plot_delta_times(
        moderate["delta_times"],
        output_path=MODERATE_3S_DELTA_TIMES_PATH,
        title="Zeitabstände bei moderat unregelmäßiger Abtastung",
        lengths=moderate["lengths"],
        x_limits=(0.0, 0.45),
    )
    plot_class_examples(
        moderate_variable["times"],
        moderate_variable["signals"],
        moderate_variable["labels"],
        moderate_variable["channel_names"],
        output_path=MODERATE_3S_VARIABLE_NOISE0P3_PATH,
        lengths=moderate_variable["lengths"],
        title="Toy-Datensatz: Irregular mit Sample-Variation und Rauschen",
    )
    plot_class_examples(
        strong["times"],
        strong["signals"],
        strong["labels"],
        strong["channel_names"],
        output_path=STRONG_3S_CLASS_EXAMPLES_PATH,
        lengths=strong["lengths"],
        title="Toy-Datensatz: strong irregular (3 Sekunden)",
    )
    plot_delta_times(
        strong["delta_times"],
        output_path=STRONG_3S_DELTA_TIMES_PATH,
        title="Zeitabstände bei stark unregelmäßiger Abtastung",
        lengths=strong["lengths"],
        x_limits=(0.0, 0.45),
    )
    plot_fixed_duration_comparison()

    for path in (
        REGULAR_3S_CLASS_EXAMPLES_PATH,
        MODERATE_3S_CLASS_EXAMPLES_PATH,
        MODERATE_3S_DELTA_TIMES_PATH,
        MODERATE_3S_VARIABLE_NOISE0P3_PATH,
        STRONG_3S_CLASS_EXAMPLES_PATH,
        STRONG_3S_DELTA_TIMES_PATH,
        FIXED_DURATION_COMPARISON_PATH,
    ):
        print(f"Saved figure to: {path}")
        print(f"Saved PDF to: {path.with_suffix('.pdf')}")


def main() -> None:
    # Erst Daten holen, dann alle Visualisierungen aus demselben Datensatz erzeugen.
    dataset = load_or_generate_dataset()
    plot_class_examples(
        dataset["times"],
        dataset["signals"],
        dataset["labels"],
        dataset["channel_names"],
    )
    strong_dataset = np.load("data/processed/toy/toy_dataset_strong_irregular.npz")
    plot_class_examples(
        strong_dataset["times"],
        strong_dataset["signals"],
        strong_dataset["labels"],
        strong_dataset["channel_names"],
        output_path=STRONG_CLASS_EXAMPLES_PATH,
    )
    plot_delta_times(
        dataset["delta_times"],
        title="Zeitabstände bei moderat unregelmäßiger Abtastung",
    )
    plot_delta_times(
        strong_dataset["delta_times"],
        output_path=STRONG_DELTA_TIMES_PATH,
        title="Zeitabstände bei stark unregelmäßiger Abtastung",
    )
    plot_sampling_comparison()
    plot_interpolation_example()
    plot_irregularity_comparison()
    plot_running_signal_comparison()

    # Kurze Konsolenausgabe fuer schnelle Kontrolle nach dem Skriptlauf.
    print(f"Saved class examples to: {CLASS_EXAMPLES_PATH}")
    print(f"Saved class examples PDF to: {CLASS_EXAMPLES_PATH.with_suffix('.pdf')}")
    print(f"Saved strong-irregular class examples to: {STRONG_CLASS_EXAMPLES_PATH}")
    print(
        "Saved strong-irregular class examples PDF to: "
        f"{STRONG_CLASS_EXAMPLES_PATH.with_suffix('.pdf')}"
    )
    print(f"Saved delta-time histogram to: {DELTA_TIMES_PATH}")
    print(f"Saved delta-time histogram PDF to: {DELTA_TIMES_PATH.with_suffix('.pdf')}")
    print(f"Saved strong-irregular delta-time histogram to: {STRONG_DELTA_TIMES_PATH}")
    print(
        "Saved strong-irregular delta-time histogram PDF to: "
        f"{STRONG_DELTA_TIMES_PATH.with_suffix('.pdf')}"
    )
    print(f"Saved sampling comparison to: {SAMPLING_COMPARISON_PATH}")
    print(
        "Saved sampling comparison PDF to: "
        f"{SAMPLING_COMPARISON_PATH.with_suffix('.pdf')}"
    )
    print(f"Saved interpolation example to: {INTERPOLATION_EXAMPLE_PATH}")
    print(
        "Saved interpolation example PDF to: "
        f"{INTERPOLATION_EXAMPLE_PATH.with_suffix('.pdf')}"
    )
    print(f"Saved irregularity comparison to: {IRREGULARITY_COMPARISON_PATH}")
    print(
        "Saved irregularity comparison PDF to: "
        f"{IRREGULARITY_COMPARISON_PATH.with_suffix('.pdf')}"
    )
    print(f"Saved running signal comparison to: {RUNNING_SIGNAL_COMPARISON_PATH}")
    print(
        "Saved running signal comparison PDF to: "
        f"{RUNNING_SIGNAL_COMPARISON_PATH.with_suffix('.pdf')}"
    )
    print(f"times shape: {dataset['times'].shape}")
    print(f"delta_times shape: {dataset['delta_times'].shape}")
    print(f"signals shape: {dataset['signals'].shape}")
    print(f"labels shape: {dataset['labels'].shape}")
