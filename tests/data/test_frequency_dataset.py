import numpy as np

from src.data.toy.generate_frequency import generate_frequency_dataset


def test_frequency_dataset_has_balanced_classes_and_variable_lengths() -> None:
    dataset = generate_frequency_dataset(n_samples=60, seed=7)

    _, class_counts = np.unique(dataset["labels"], return_counts=True)
    assert np.all(class_counts == 10)
    assert len(np.unique(dataset["lengths"])) > 1
    assert np.all(dataset["times"][:, 0] == 0.0)

    final_times = dataset["times"][
        np.arange(len(dataset["lengths"])),
        dataset["lengths"] - 1,
    ]
    assert np.allclose(final_times, 3.0)


def test_frequency_dataset_uses_same_amplitude_and_expected_frequency() -> None:
    dataset = generate_frequency_dataset(n_samples=12, seed=3)

    for sample_idx, class_id in enumerate(dataset["labels"]):
        length = dataset["lengths"][sample_idx]
        times = dataset["times"][sample_idx, :length]
        signal = dataset["signals"][sample_idx, :length, 0]
        frequency = dataset["class_frequencies_hz"][class_id]
        expected = dataset["amplitude"] * np.sin(2 * np.pi * frequency * times)
        assert np.allclose(signal, expected)


def test_frequency_dataset_padding_and_seed_are_reproducible() -> None:
    first = generate_frequency_dataset(n_samples=24, seed=11)
    second = generate_frequency_dataset(n_samples=24, seed=11)

    for key in ("times", "delta_times", "signals", "lengths", "labels"):
        assert np.array_equal(first[key], second[key])

    for sample_idx, length in enumerate(first["lengths"]):
        assert np.all(first["delta_times"][sample_idx, length:] == 0.0)
        assert np.all(
            first["signals"][sample_idx, length:]
            == first["signals"][sample_idx, length - 1]
        )


def test_extreme_sampling_is_sparser_than_strong_sampling() -> None:
    strong = generate_frequency_dataset(
        n_samples=600,
        sampling_strength="strong",
        seed=13,
    )
    extreme = generate_frequency_dataset(
        n_samples=600,
        sampling_strength="extreme",
        seed=13,
    )

    assert extreme["lengths"].mean() < strong["lengths"].mean()
    assert extreme["delta_times"].max() > strong["delta_times"].max()


def test_controlled_sampling_has_variable_and_decreasing_lengths() -> None:
    regular = generate_frequency_dataset(
        n_samples=60,
        sampling_level=0,
        seed=13,
    )
    irregular = generate_frequency_dataset(
        n_samples=60,
        sampling_level=9,
        seed=13,
    )

    assert np.all(regular["lengths"] == 45)
    assert len(np.unique(irregular["lengths"])) > 1
    assert irregular["lengths"].mean() < regular["lengths"].mean()
    assert np.allclose(regular["delta_times"][:, 1:].std(axis=1), 0.0)
    valid_irregular_gaps = np.concatenate(
        [
            irregular["delta_times"][sample_idx, 1:length]
            for sample_idx, length in enumerate(irregular["lengths"])
        ]
    )
    assert valid_irregular_gaps.std() > 0.0
    assert str(irregular["sampling_mode"]) == (
        "controlled_irregular_fixed_duration_frequency"
    )
