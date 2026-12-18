from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


REQUIRED_KEYS = {
    "times",
    "delta_times",
    "signals",
    "labels",
    "channel_names",
}


class ToyHARDataset(Dataset):
    """PyTorch Dataset wrapper for the generated HAR-like toy dataset."""

    def __init__(
        self,
        dataset_path: str | Path = "data/processed/toy/toy_dataset.npz",
        indices: Iterable[int] | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {self.dataset_path}. "
                "Run src/data/toy/generate.py first."
            )

        data = np.load(self.dataset_path)
        missing_keys = REQUIRED_KEYS.difference(data.files)
        if missing_keys:
            raise ValueError(
                f"Dataset is missing required keys: {sorted(missing_keys)}. "
                "Regenerate it with src/data/toy/generate.py."
            )

        # Alle Arrays bleiben sample-aligned: Index i gehoert in jedem Array zum
        # selben Zeitreihenfenster und Label.
        self.times = data["times"]
        self.delta_times = data["delta_times"]
        self.signals = data["signals"]
        self.labels = data["labels"]
        self.channel_names = data["channel_names"]

        # Neue Datensaetze enthalten die echten Sequenzlaengen. Fuer alte Dateien
        # ohne lengths gilt rueckwaertskompatibel die komplette Array-Breite.
        self.lengths = (
            data["lengths"]
            if "lengths" in data.files
            else np.full(len(self.labels), self.times.shape[1], dtype=np.int64)
        )

        self._validate_shapes()

        # Optional nur bestimmte Samples nutzen, z.B. fuer Train/Val/Test-Splits.
        selected_indices = np.arange(len(self.labels))
        if indices is not None:
            selected_indices = np.asarray(list(indices), dtype=np.int64)

        self.indices = selected_indices

    def _validate_shapes(self) -> None:
        """Check that all loaded arrays describe the same number of samples."""
        n_samples = len(self.labels)
        if self.times.shape != self.delta_times.shape:
            raise ValueError("times and delta_times must have the same shape")
        if self.signals.shape[:2] != self.times.shape:
            raise ValueError("signals must have shape (n_samples, seq_len, n_channels)")
        if self.signals.shape[2] != len(self.channel_names):
            raise ValueError("channel_names must match the signal channel dimension")
        if self.lengths.shape != (n_samples,):
            raise ValueError("lengths must have shape (n_samples,)")
        if np.any(self.lengths <= 0) or np.any(self.lengths > self.times.shape[1]):
            raise ValueError("lengths contains invalid sequence lengths")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample_idx = int(self.indices[idx])

        # PyTorch-Modelle erwarten float32 fuer Eingaben und long fuer Klassenlabels.
        return {
            "times": torch.as_tensor(self.times[sample_idx], dtype=torch.float32),
            "delta_times": torch.as_tensor(
                self.delta_times[sample_idx],
                dtype=torch.float32,
            ),
            "signals": torch.as_tensor(self.signals[sample_idx], dtype=torch.float32),
            # Der DataLoader fasst diese Einzelwerte spaeter zu einem Vektor
            # der Form (batch_size,) zusammen.
            "length": torch.as_tensor(self.lengths[sample_idx], dtype=torch.long),
            "label": torch.as_tensor(self.labels[sample_idx], dtype=torch.long),
        }
