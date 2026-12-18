from src.analysis.benchmark_ehunam_cfc_bucketing import (
    length_bucket_batches,
    padding_fraction,
    random_batches,
)


def test_length_bucketing_preserves_samples_and_reduces_padding() -> None:
    indices = list(range(16))
    lengths = {index: 10 if index % 2 == 0 else 100 for index in indices}
    random = random_batches(indices, batch_size=4, seed=3)
    bucketed = length_bucket_batches(
        indices,
        lengths,
        batch_size=4,
        seed=3,
        bucket_size_multiplier=4,
    )

    assert sorted(index for batch in bucketed for index in batch) == indices
    assert padding_fraction(bucketed, lengths) < padding_fraction(random, lengths)


def test_length_bucketing_is_reproducible() -> None:
    indices = list(range(20))
    lengths = {index: index + 1 for index in indices}

    first = length_bucket_batches(indices, lengths, 4, seed=7)
    second = length_bucket_batches(indices, lengths, 4, seed=7)

    assert first == second
