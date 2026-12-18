"""Reusable split utilities for dataset-specific experiment pipelines."""

import numpy as np


def make_split_indices(
    n_samples: int,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible random train, validation, and test indices."""
    # Nur die Indexreihenfolge wird zufällig erzeugt; das Dataset selbst bleibt
    # unverändert und kann von mehreren Experimentläufen wiederverwendet werden.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    train_end = int(n_samples * train_fraction)
    val_end = train_end + int(n_samples * val_fraction)

    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


def subsample_train_indices(
    train_indices: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Select a reproducible, class-balanced fraction of a training split."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("training_data_fraction must be in the interval (0, 1]")
    if fraction == 1.0:
        return train_indices

    # Jede im Trainingssplit vorhandene Klasse behält mindestens ein Sample.
    # Das verhindert, dass seltene Klassen bei kleinen Datenanteilen verschwinden.
    rng = np.random.default_rng(seed)
    selected = []
    train_labels = labels[train_indices]
    for class_id in np.unique(train_labels):
        class_indices = train_indices[train_labels == class_id]
        class_size = max(1, int(round(len(class_indices) * fraction)))
        selected.extend(rng.permutation(class_indices)[:class_size])

    return rng.permutation(np.asarray(selected, dtype=np.int64))
