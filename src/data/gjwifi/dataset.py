"""PyTorch dataset for cached GJWiFi windows and artificial packet loss."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .preprocessing import DEFAULT_PROCESSED_ROOT, INPUT_SIZE


def _loss_rate(value: float | Mapping[str, float], split: str) -> float:
    rate = float(value.get(split, 0.0) if isinstance(value, Mapping) else value)
    if not 0.0 <= rate < 1.0:
        raise ValueError("packet loss rates must be in [0, 1)")
    return rate


def packet_keep_indices(
    length: int, rate: float, *, sample_id: str, seed: int, model: str = "iid",
    burst_length: int = 8,
) -> np.ndarray:
    """Return deterministic kept packets while preserving both window endpoints."""
    if length < 2:
        raise ValueError("packet loss requires at least two packets")
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    if model not in {"iid", "burst", "mixed"}:
        raise ValueError("packet_loss_model must be 'iid', 'burst', or 'mixed'")
    if burst_length < 1:
        raise ValueError("burst_length must be positive")
    drop_count = min(length - 2, int(round(length * rate)))
    if drop_count == 0:
        return np.arange(length, dtype=np.int64)
    digest = hashlib.sha256(f"{seed}:{sample_id}:{rate}:{model}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    effective_model = (
        ("iid", "burst")[digest[8] % 2] if model == "mixed" else model
    )
    candidates = np.arange(1, length - 1, dtype=np.int64)
    if effective_model == "iid":
        dropped = rng.choice(candidates, size=drop_count, replace=False)
    else:
        remaining = set(int(value) for value in candidates)
        dropped_values: list[int] = []
        while remaining and len(dropped_values) < drop_count:
            start = int(rng.choice(np.fromiter(remaining, dtype=np.int64)))
            for index in range(start, min(length - 1, start + burst_length)):
                if index in remaining:
                    remaining.remove(index); dropped_values.append(index)
                    if len(dropped_values) == drop_count:
                        break
        dropped = np.asarray(dropped_values, dtype=np.int64)
    keep = np.ones(length, dtype=bool); keep[dropped] = False
    return np.flatnonzero(keep)


class GJWiFiDataset(Dataset):
    def __init__(
        self, manifest_path: str | Path, *,
        processed_root: str | Path = DEFAULT_PROCESSED_ROOT,
        normalization_path: str | Path | None = None,
        normalization_mode: str = "stored",
        require_normalization: bool = True,
        packet_loss_rate: float | Mapping[str, float] = 0.0,
        packet_loss_seed: int = 0,
        packet_loss_model: str = "iid",
        burst_length: int = 8,
        packet_loss_time_mode: str = "preserve",
        packet_loss_resample_each_epoch: bool = False,
        packet_loss_rate_choices: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.processed_root = Path(processed_root)
        with self.manifest_path.open(encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError(f"Empty GJWiFi manifest: {manifest_path}")
        required = {
            "window_id", "recording_id", "subject", "environment", "condition",
            "label", "split",
            "signals_relative_path", "times_relative_path", "frame_start", "frame_stop",
            "frame_count",
        }
        missing = required.difference(self.rows[0])
        if missing:
            raise ValueError(f"GJWiFi manifest is missing: {sorted(missing)}")
        self.labels = np.asarray([int(row["label"]) for row in self.rows], dtype=np.int64)
        self.split_assignments = np.asarray([row["split"] for row in self.rows], dtype=str)
        self.packet_loss_rate = packet_loss_rate
        self.packet_loss_seed = packet_loss_seed
        self.packet_loss_model = packet_loss_model
        self.burst_length = burst_length
        self.packet_loss_resample_each_epoch = packet_loss_resample_each_epoch
        self._packet_loss_epoch = 0
        self.packet_loss_rate_choices = {
            split: tuple(float(rate) for rate in rates)
            for split, rates in (packet_loss_rate_choices or {}).items()
        }
        for split, rates in self.packet_loss_rate_choices.items():
            if not rates:
                raise ValueError(f"packet loss rate choices for {split} are empty")
            if any(not 0.0 <= rate < 1.0 for rate in rates):
                raise ValueError("packet loss rate choices must be in [0, 1)")
        if packet_loss_time_mode not in {"preserve", "compressed"}:
            raise ValueError(
                "packet_loss_time_mode must be 'preserve' or 'compressed'"
            )
        self.packet_loss_time_mode = packet_loss_time_mode
        if normalization_mode not in {
            "stored",
            "recording_minmax",
            "window_minmax",
        }:
            raise ValueError(
                "normalization_mode must be 'stored', 'recording_minmax', "
                "or 'window_minmax'"
            )
        self.normalization_mode = normalization_mode
        self.sequence_lengths = np.asarray(
            [
                len(packet_keep_indices(
                    int(row["frame_count"]), self._loss_rate_for_row(row),
                    sample_id=row["window_id"], seed=packet_loss_seed,
                    model=packet_loss_model, burst_length=burst_length,
                ))
                for row in self.rows
            ], dtype=np.int64,
        )
        self.input_size = INPUT_SIZE
        unique_labels = sorted(set(int(value) for value in self.labels))
        if unique_labels != list(range(len(unique_labels))):
            raise ValueError(f"GJWiFi labels must be contiguous from zero: {unique_labels}")
        self.num_classes = len(unique_labels)
        self._signals: dict[str, np.ndarray] = {}
        self._times: dict[str, np.ndarray] = {}
        self._recording_bounds: dict[tuple[str, str], tuple[int, int]] = {}
        self._recording_minmax: dict[
            tuple[str, str], tuple[np.ndarray, np.ndarray]
        ] = {}
        for row in self.rows:
            key = (row["signals_relative_path"], row["recording_id"])
            start, stop = int(row["frame_start"]), int(row["frame_stop"])
            if key in self._recording_bounds:
                previous_start, previous_stop = self._recording_bounds[key]
                start, stop = min(start, previous_start), max(stop, previous_stop)
            self._recording_bounds[key] = (start, stop)
        self.normalization_mean: np.ndarray | None = None
        self.normalization_std: np.ndarray | None = None
        self.normalization_minimum: np.ndarray | None = None
        self.normalization_range: np.ndarray | None = None
        self.normalization_path = Path(normalization_path) if normalization_path else None
        if (
            self.normalization_mode == "stored"
            and self.normalization_path is not None
            and self.normalization_path.exists()
        ):
            with np.load(self.normalization_path, allow_pickle=False) as stats:
                if {"mean", "standard_deviation"}.issubset(stats.files):
                    self.normalization_mean = np.asarray(stats["mean"], dtype=np.float32)
                    self.normalization_std = np.asarray(
                        stats["standard_deviation"], dtype=np.float32
                    )
                    valid = (
                        self.normalization_mean.shape == (INPUT_SIZE,)
                        and self.normalization_std.shape == (INPUT_SIZE,)
                        and np.all(self.normalization_std > 0)
                    )
                elif {"minimum", "value_range"}.issubset(stats.files):
                    self.normalization_minimum = np.asarray(
                        stats["minimum"], dtype=np.float32
                    )
                    self.normalization_range = np.asarray(
                        stats["value_range"], dtype=np.float32
                    )
                    valid = (
                        self.normalization_minimum.shape == (INPUT_SIZE,)
                        and self.normalization_range.shape == (INPUT_SIZE,)
                        and np.all(self.normalization_range > 0)
                    )
                else:
                    valid = False
            if not valid:
                raise ValueError(f"Invalid GJWiFi normalization: {normalization_path}")
        elif self.normalization_mode == "stored" and require_normalization:
            raise FileNotFoundError(f"GJWiFi normalization missing: {normalization_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Select a reproducible packet-loss mask for the current epoch."""
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self._packet_loss_epoch = int(epoch)

    def _loss_seed(self, split: str) -> int:
        if self.packet_loss_resample_each_epoch and split == "train":
            return self.packet_loss_seed + self._packet_loss_epoch
        return self.packet_loss_seed

    def _loss_rate_for_row(self, row: Mapping[str, str]) -> float:
        split = row["split"]
        choices = self.packet_loss_rate_choices.get(split)
        if choices is None:
            return _loss_rate(self.packet_loss_rate, split)
        seed = self._loss_seed(split)
        digest = hashlib.sha256(
            f"rate:{seed}:{row['window_id']}".encode()
        ).digest()
        return choices[int.from_bytes(digest[:8], "little") % len(choices)]

    def _shard(self, relative_path: str, *, times: bool = False) -> np.ndarray:
        cache = self._times if times else self._signals
        if relative_path not in cache:
            cache[relative_path] = np.load(
                self.processed_root / relative_path, mmap_mode="r", allow_pickle=False
            )
        return cache[relative_path]

    def _recording_statistics(
        self, row: dict[str, str]
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (row["signals_relative_path"], row["recording_id"])
        if key not in self._recording_minmax:
            start, stop = self._recording_bounds[key]
            recording = np.asarray(
                self._shard(row["signals_relative_path"])[start:stop],
                dtype=np.float32,
            )
            minimum = recording.min(axis=0)
            value_range = recording.max(axis=0) - minimum
            value_range[value_range < 1e-6] = 1.0
            self._recording_minmax[key] = (minimum, value_range)
        return self._recording_minmax[key]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        start, stop = int(row["frame_start"]), int(row["frame_stop"])
        full_length = int(row["frame_count"])
        if stop - start != full_length:
            raise ValueError(f"Invalid frame range for {row['window_id']}")
        signals = np.asarray(
            self._shard(row["signals_relative_path"])[start:stop], dtype=np.float32
        )
        times = np.asarray(
            self._shard(row["times_relative_path"], times=True)[start:stop],
            dtype=np.float32,
        ).copy()
        nominal_interval = float(np.median(np.diff(times)))
        rate = self._loss_rate_for_row(row)
        keep = packet_keep_indices(
            full_length, rate, sample_id=row["window_id"],
            seed=self._loss_seed(row["split"]),
            model=self.packet_loss_model, burst_length=self.burst_length,
        )
        window_statistics = None
        if self.normalization_mode == "window_minmax":
            minimum = signals.min(axis=0)
            value_range = signals.max(axis=0) - minimum
            value_range[value_range < 1e-6] = 1.0
            window_statistics = (minimum, value_range)
        signals = signals[keep]
        kept_times = times[keep]
        if self.packet_loss_time_mode == "compressed":
            # Close only the nominal time slots belonging to removed packets.
            # With zero loss this is exactly identical to the original times;
            # the natural timestamp jitter of retained packets is also kept.
            removed_before = keep - np.arange(len(keep), dtype=np.int64)
            times = kept_times - removed_before.astype(np.float32) * nominal_interval
        else:
            times = kept_times
        if self.normalization_mode == "recording_minmax":
            minimum, value_range = self._recording_statistics(row)
            signals = (signals - minimum) / value_range
        elif window_statistics is not None:
            minimum, value_range = window_statistics
            signals = (signals - minimum) / value_range
        elif self.normalization_mean is not None and self.normalization_std is not None:
            signals = (signals - self.normalization_mean) / self.normalization_std
        elif (
            self.normalization_minimum is not None
            and self.normalization_range is not None
        ):
            signals = (signals - self.normalization_minimum) / self.normalization_range
        times -= times[0]
        delta_times = np.zeros_like(times); delta_times[1:] = np.diff(times)
        return {
            "signals": torch.from_numpy(np.array(signals, dtype=np.float32, copy=True)),
            "times": torch.from_numpy(times), "delta_times": torch.from_numpy(delta_times),
            "length": torch.tensor(len(times), dtype=torch.long),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "subject": torch.tensor(int(row["subject"]), dtype=torch.long),
            "environment": torch.tensor(int(row["environment"]), dtype=torch.long),
            "condition": torch.tensor(int(row["condition"]), dtype=torch.long),
            "sample_id": row["window_id"], "split": row["split"],
        }


def collate_gjwifi_samples(
    samples: list[dict[str, torch.Tensor | str]],
) -> dict[str, torch.Tensor | list[str]]:
    if not samples:
        raise ValueError("Cannot collate an empty GJWiFi batch")
    batch: dict[str, torch.Tensor | list[str]] = {}
    for key in ("signals", "times"):
        sequences = [sample[key] for sample in samples]  # type: ignore[list-item]
        padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        for sample_index, sequence in enumerate(sequences):
            if sequence.shape[0] < padded.shape[1]:
                padded[sample_index, sequence.shape[0]:] = sequence[-1]
        batch[key] = padded
    batch["delta_times"] = pad_sequence(
        [sample["delta_times"] for sample in samples],  # type: ignore[list-item]
        batch_first=True, padding_value=0.0,
    )
    for key in ("length", "label", "subject", "environment", "condition"):
        batch[key] = torch.stack([sample[key] for sample in samples])  # type: ignore[list-item]
    for key in ("sample_id", "split"):
        batch[key] = [str(sample[key]) for sample in samples]
    return batch
