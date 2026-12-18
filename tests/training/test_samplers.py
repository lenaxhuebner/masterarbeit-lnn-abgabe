import numpy as np

from src.training import LengthBucketBatchSampler


def _padding_fraction(batches: list[list[int]], lengths: np.ndarray) -> float:
    real = sum(int(lengths[index]) for batch in batches for index in batch)
    padded = sum(len(batch) * int(lengths[batch].max()) for batch in batches)
    return 1.0 - real / padded


def test_length_bucket_sampler_preserves_every_sample() -> None:
    sampler = LengthBucketBatchSampler(
        [5, 20, 6, 19, 7, 18, 8, 17],
        2,
        shuffle=True,
        seed=4,
        bucket_size_multiplier=2,
    )

    batches = list(sampler)

    assert sorted(index for batch in batches for index in batch) == list(range(8))
    assert len(batches) == 4


def test_length_bucket_sampler_is_reproducible_and_changes_each_epoch() -> None:
    first = LengthBucketBatchSampler(range(1, 33), 4, shuffle=True, seed=7)
    second = LengthBucketBatchSampler(range(1, 33), 4, shuffle=True, seed=7)

    first_epoch = list(first)

    assert first_epoch == list(second)
    assert first_epoch != list(first)


def test_length_bucket_sampler_reduces_padding() -> None:
    lengths = np.asarray(([5, 100] * 32), dtype=np.int64)
    random_batches = np.random.default_rng(2).permutation(64).reshape(-1, 8).tolist()
    bucketed_batches = list(
        LengthBucketBatchSampler(
            lengths,
            8,
            shuffle=False,
            seed=2,
        )
    )

    assert _padding_fraction(bucketed_batches, lengths) < _padding_fraction(
        random_batches, lengths
    )
