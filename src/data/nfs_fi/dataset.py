"""PyTorch dataset for cached variable-length NFS-Fi samples."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .preprocessing import DEFAULT_PROCESSED_ROOT, INPUT_SIZE


class NFSFiDataset(Dataset):
    """Read individual activity samples without loading full MATLAB domains."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
        normalization_path: str | Path | None = None,
        require_normalization: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.processed_root = Path(processed_root)
        with self.manifest_path.open(encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"Empty NFS-Fi manifest: {manifest_path}")
        required = {
            "sample_id", "domain", "label", "scenario", "signals_relative_path",
            "times_relative_path", "frame_start", "frame_stop", "frame_count", "split",
        }
        missing = required.difference(self.rows[0])
        if missing:
            raise ValueError(f"NFS-Fi manifest is missing: {sorted(missing)}")
        self.labels = np.asarray([int(row["label"]) for row in self.rows], dtype=np.int64)
        self.split_assignments = np.asarray([row["split"] for row in self.rows], dtype=str)
        self.sequence_lengths = np.asarray(
            [int(row["frame_count"]) for row in self.rows], dtype=np.int64
        )
        self.input_size = INPUT_SIZE
        self.num_classes = 10
        self._signals: dict[str, np.ndarray] = {}
        self._times: dict[str, np.ndarray] = {}

        self.normalization_path = Path(normalization_path) if normalization_path else None
        self.normalization_mean: np.ndarray | None = None
        self.normalization_std: np.ndarray | None = None
        if self.normalization_path is not None and self.normalization_path.exists():
            with np.load(self.normalization_path, allow_pickle=False) as stats:
                self.normalization_mean = np.asarray(stats["mean"], dtype=np.float32)
                self.normalization_std = np.asarray(
                    stats["standard_deviation"], dtype=np.float32
                )
            if (
                self.normalization_mean.shape != (INPUT_SIZE,)
                or self.normalization_std.shape != (INPUT_SIZE,)
                or np.any(self.normalization_std <= 0)
            ):
                raise ValueError(f"Invalid NFS-Fi normalization: {normalization_path}")
        elif require_normalization:
            raise FileNotFoundError(f"NFS-Fi normalization missing: {normalization_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _shard(self, relative_path: str, *, times: bool = False) -> np.ndarray:
        cache = self._times if times else self._signals
        if relative_path not in cache:
            path = self.processed_root / relative_path
            cache[relative_path] = np.load(path, mmap_mode="r", allow_pickle=False)
        return cache[relative_path]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        start, stop = int(row["frame_start"]), int(row["frame_stop"])
        length = int(row["frame_count"])
        if stop - start != length:
            raise ValueError(f"Invalid frame range for {row['sample_id']}")
        signal_shard = self._shard(row["signals_relative_path"])
        time_shard = self._shard(row["times_relative_path"], times=True)
        signals = np.asarray(signal_shard[start:stop], dtype=np.float32)
        times = np.asarray(time_shard[start:stop], dtype=np.float32).copy()
        if signals.shape != (length, INPUT_SIZE) or times.shape != (length,):
            raise ValueError(f"Invalid cached sample: {row['sample_id']}")
        if self.normalization_mean is not None and self.normalization_std is not None:
            signals = (signals - self.normalization_mean) / self.normalization_std
        times -= times[0]
        delta_times = np.zeros_like(times)
        delta_times[1:] = np.diff(times)
        return {
            "signals": torch.from_numpy(np.array(signals, dtype=np.float32, copy=True)),
            "times": torch.from_numpy(times),
            "delta_times": torch.from_numpy(delta_times),
            "length": torch.tensor(length, dtype=torch.long),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "domain": torch.tensor(int(row["domain"]), dtype=torch.long),
            "scenario": torch.tensor(int(row["scenario"]), dtype=torch.long),
            "sample_id": row["sample_id"],
            "split": row["split"],
        }


def collate_nfs_fi_samples(
    samples: list[dict[str, torch.Tensor | str]],
) -> dict[str, torch.Tensor | list[str]]:
    if not samples:
        raise ValueError("Cannot collate an empty NFS-Fi batch")
    batch: dict[str, torch.Tensor | list[str]] = {}
    for key in ("signals", "times"):
        sequences = [sample[key] for sample in samples]  # type: ignore[list-item]
        padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        for sample_index, sequence in enumerate(sequences):
            length = sequence.shape[0]
            if length < padded.shape[1]:
                padded[sample_index, length:] = sequence[-1]
        batch[key] = padded
    batch["delta_times"] = pad_sequence(
        [sample["delta_times"] for sample in samples],  # type: ignore[list-item]
        batch_first=True,
        padding_value=0.0,
    )
    for key in ("length", "label", "domain", "scenario"):
        batch[key] = torch.stack(
            [sample[key] for sample in samples]  # type: ignore[list-item]
        )
    for key in ("sample_id", "split"):
        batch[key] = [str(sample[key]) for sample in samples]
    return batch

