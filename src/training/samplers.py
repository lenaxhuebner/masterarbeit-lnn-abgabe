"""Batch samplers for variable-length temporal datasets."""

from collections.abc import Iterator, Sequence
import math

import numpy as np
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similarly long sequences while retaining stochastic batches.

    The indices yielded here are local to the dataset passed to ``DataLoader``.
    During training, samples are shuffled, split into larger random pools and
    sorted by length only inside each pool. This reduces padding without making
    a whole epoch globally ordered by sequence length.
    """

    def __init__(
        self,
        lengths: Sequence[int] | np.ndarray,
        batch_size: int,
        *,
        shuffle: bool,
        seed: int,
        bucket_size_multiplier: int = 10,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.int64)
        if self.lengths.ndim != 1 or self.lengths.size == 0:
            raise ValueError("lengths must be a non-empty one-dimensional array")
        if np.any(self.lengths <= 0):
            raise ValueError("all sequence lengths must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if bucket_size_multiplier <= 0:
            raise ValueError("bucket_size_multiplier must be positive")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_size_multiplier = bucket_size_multiplier
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(self.lengths.size / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        if not self.shuffle:
            ordered = np.argsort(-self.lengths, kind="stable").tolist()
            yield from (
                ordered[start : start + self.batch_size]
                for start in range(0, len(ordered), self.batch_size)
            )
            return

        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        shuffled = rng.permutation(self.lengths.size).tolist()
        pool_size = self.batch_size * self.bucket_size_multiplier
        batches: list[list[int]] = []
        for start in range(0, len(shuffled), pool_size):
            pool = shuffled[start : start + pool_size]
            pool.sort(key=self.lengths.__getitem__, reverse=True)
            batches.extend(
                pool[offset : offset + self.batch_size]
                for offset in range(0, len(pool), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches
