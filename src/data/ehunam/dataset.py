"""PyTorch dataset for time-indexed EHUNAM CSI windows."""

import csv
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .loso import SPLIT_PROTOCOL as LOSO_SPLIT_PROTOCOL
from .loading import active_subcarrier_indices, load_recording
from .phase import sanitize_phase_lrt
from .preprocessing import (
    DEFAULT_PROCESSED_ROOT,
    processed_phase_lrt_path,
    processed_recording_paths,
)
from .splitting import validate_split_integrity


DEFAULT_WINDOW_MANIFEST = Path(
    "data/manifests/ehunam/loso/fold_test_f.csv"
)
DEFAULT_DATA_ROOT = Path("data/raw/ehunam")
DEFAULT_NORMALIZATION_PATH = Path(
    "data/processed/ehunam/normalization/loso/"
    "fold_test_f_train_subcarrier_standardization.npz"
)
# Die Reihenfolge ist gleichzeitig die feste Zuordnung von Aktivitaetscode zu
# numerischem Klassenlabel, z.B. W -> 0 und F -> 5.
ACTIVITIES = ("W", "S", "J", "T", "G", "F")
ACTIVITY_TO_LABEL = {activity: index for index, activity in enumerate(ACTIVITIES)}
FEATURE_REPRESENTATIONS = (
    "amplitude",
    "phase_lrt",
    "amplitude_phase_lrt",
)
# Das Dataset benoetigt nicht alle Spalten des Analysemanifests. Diese Teilmenge
# reicht aus, um Rohdatei, Fensterslice, Label, Split und Qualitaet zu bestimmen.
REQUIRED_WINDOW_FIELDS = frozenset(
    {
        "window_id",
        "relative_path",
        "recording_group_id",
        "receiver",
        "subject",
        "activity",
        "split",
        "valid_frame_start",
        "valid_frame_stop",
        "frame_count",
        "observed_duration_seconds",
    }
)


@dataclass(frozen=True)
class _PreparedRecording:
    """Cleaned per-frame arrays cached while windows from one file are read."""

    # Ein vorbereitetes Recording enthaelt bereits nur gueltige Frames und
    # aktive Subtraeger. So muss diese Arbeit nicht fuer jedes Fenster derselben
    # MAT-Datei wiederholt werden.
    amplitudes: np.ndarray | None
    phase_lrt: np.ndarray | None
    relative_times: np.ndarray


def read_window_rows(path: str | Path) -> list[dict[str, str]]:
    """Read and validate the lightweight window manifest."""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_WINDOW_FIELDS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Window manifest {path} is missing columns: "
                + ", ".join(sorted(missing))
            )
        # csv.DictReader liefert bewusst Strings. Numerische Felder werden erst
        # beim Zugriff konvertiert, weil nicht alle Spalten numerisch sind.
        rows = list(reader)
    if not rows:
        raise ValueError(f"Window manifest {path} is empty")
    unknown = sorted({row["activity"] for row in rows}.difference(ACTIVITY_TO_LABEL))
    if unknown:
        raise ValueError("Unknown EHUNAM activities: " + ", ".join(unknown))
    return rows


class EHUNAMWindowDataset(Dataset):
    """Load variable-length CSI windows without temporal aggregation."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_WINDOW_MANIFEST,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        *,
        cache_size: int = 1,
        processed_root: str | Path | None = None,
        use_processed: bool = True,
        require_processed: bool = False,
        normalization_path: str | Path | None = None,
        use_normalization: bool = True,
        require_normalization: bool = False,
        feature_representation: str = "amplitude",
    ) -> None:
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        if feature_representation not in FEATURE_REPRESENTATIONS:
            raise ValueError(
                "feature_representation must be one of "
                f"{FEATURE_REPRESENTATIONS}, got {feature_representation!r}"
            )
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.processed_root = (
            DEFAULT_PROCESSED_ROOT if processed_root is None else Path(processed_root)
        )
        # Der Projektcache gehoert eindeutig zur Standard-Rohdatenwurzel. Bei
        # Tests oder alternativen Datenwurzeln wird er nur verwendet, wenn auch
        # der passende processed_root explizit uebergeben wurde.
        uses_standard_data_root = self.data_root.resolve() == DEFAULT_DATA_ROOT.resolve()
        self.use_processed = use_processed and (
            processed_root is not None or uses_standard_data_root
        )
        self.require_processed = require_processed
        self.feature_representation = feature_representation
        self.rows = read_window_rows(self.manifest_path)
        # Auch beim Training noch einmal absichern, dass weder eine Person noch
        # eine physische Receiver-Gruppe ueber mehrere Splits verteilt wurde.
        protocols = {row.get("split_protocol", "") for row in self.rows}
        is_recording_split_loso = protocols == {LOSO_SPLIT_PROTOCOL}
        validate_split_integrity(
            self.rows,
            allow_train_validation_subject_overlap=is_recording_split_loso,
        )
        # Das eindimensionale Labelarray wird auch vom gemeinsamen Runner fuer
        # Splitstatistiken und klassenbalanciertes Subsampling verwendet.
        self.labels = np.asarray(
            [ACTIVITY_TO_LABEL[row["activity"]] for row in self.rows],
            dtype=np.int64,
        )
        self.split_assignments = np.asarray(
            [row["split"] for row in self.rows], dtype=str
        )
        # Die ausgewaehlten 80-MHz-HAR-Aufnahmen besitzen nach Anwendung der
        # EHUNAM-Referenzmaske 241 aktive von urspruenglich 256 Subtraegern.
        self.subcarrier_count = 241
        self.input_size = self.subcarrier_count * (
            2 if feature_representation == "amplitude_phase_lrt" else 1
        )
        self.num_classes = len(ACTIVITIES)
        self.cache_size = cache_size
        self._recording_cache: OrderedDict[str, _PreparedRecording] = OrderedDict()

        if normalization_path is None:
            feature_label = (
                "subcarrier"
                if feature_representation == "amplitude"
                else feature_representation
            )
            effective_normalization_path = DEFAULT_NORMALIZATION_PATH.with_name(
                f"fold_test_f_train_{feature_label}_standardization.npz"
            )
        else:
            effective_normalization_path = Path(normalization_path)
        # Wie beim Aufnahme-Cache wird die Projektstandardisierung fuer eigene
        # Datenwurzeln nur nach expliziter Pfadangabe verwendet.
        should_normalize = use_normalization and (
            normalization_path is not None or uses_standard_data_root
        )
        self.normalization_mean: np.ndarray | None = None
        self.normalization_std: np.ndarray | None = None
        self.normalization_path: Path | None = None
        if should_normalize and effective_normalization_path.exists():
            with np.load(effective_normalization_path, allow_pickle=False) as stats:
                mean = np.asarray(stats["mean"], dtype=np.float32)
                std = np.asarray(stats["standard_deviation"], dtype=np.float32)
            if mean.shape != (self.input_size,) or std.shape != (self.input_size,):
                raise ValueError(
                    f"Invalid EHUNAM normalization shape in "
                    f"{effective_normalization_path}"
                )
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
                raise ValueError("EHUNAM normalization contains non-finite values")
            if np.any(std <= 0):
                raise ValueError("EHUNAM normalization std must be positive")
            self.normalization_mean = mean
            self.normalization_std = std
            self.normalization_path = effective_normalization_path
        elif require_normalization:
            raise FileNotFoundError(
                f"EHUNAM normalization missing: {effective_normalization_path}. "
                "Run python -m src.data.ehunam.normalization first."
            )

        expected_splits = {"train", "validation", "test"}
        actual_splits = set(self.split_assignments)
        if actual_splits != expected_splits:
            raise ValueError(
                f"Expected splits {sorted(expected_splits)}, got {sorted(actual_splits)}"
            )

    def __len__(self) -> int:
        # Eine CSV-Zeile entspricht genau einem Dataset-Sample.
        return len(self.rows)

    def _prepare_recording(self, relative_path: str) -> _PreparedRecording:
        """Load one recording with the configured active-carrier features."""
        amplitudes_path, times_path = processed_recording_paths(
            relative_path, self.processed_root
        )
        phase_path = processed_phase_lrt_path(relative_path, self.processed_root)
        needs_amplitude = self.feature_representation != "phase_lrt"
        needs_phase = self.feature_representation != "amplitude"
        required_feature_paths_exist = (
            (not needs_amplitude or amplitudes_path.exists())
            and (not needs_phase or phase_path.exists())
        )
        if self.use_processed and required_feature_paths_exist and times_path.exists():
            # mmap_mode liest beim Zugriff nur die benoetigten Dateiseiten. So
            # kann ein zufaelliges Fenster geladen werden, ohne die komplette
            # vorbereitete Aufnahme in den RAM zu kopieren.
            amplitudes = (
                np.load(amplitudes_path, mmap_mode="r", allow_pickle=False)
                if needs_amplitude
                else None
            )
            phase_lrt = (
                np.load(phase_path, mmap_mode="r", allow_pickle=False)
                if needs_phase
                else None
            )
            relative_times = np.load(times_path, mmap_mode="r", allow_pickle=False)
            reference = amplitudes if amplitudes is not None else phase_lrt
            assert reference is not None
            if reference.ndim != 2 or reference.shape[1] != self.subcarrier_count:
                raise ValueError(f"Invalid processed features for {relative_path}")
            if amplitudes is not None and amplitudes.shape != reference.shape:
                raise ValueError(f"Invalid processed amplitudes: {amplitudes_path}")
            if phase_lrt is not None and phase_lrt.shape != reference.shape:
                raise ValueError(f"Invalid processed LRT phase: {phase_path}")
            if relative_times.shape != (reference.shape[0],):
                raise ValueError(f"Invalid processed time axis: {times_path}")
            return _PreparedRecording(amplitudes, phase_lrt, relative_times)
        if self.require_processed:
            raise FileNotFoundError(
                f"Processed EHUNAM recording missing for {relative_path}. "
                "Run python -m src.data.ehunam.preprocessing"
                + (" --include-phase-lrt" if needs_phase else "")
                + " first."
            )

        # load_recording wendet dieselbe Zeitstempelmaske an, auf deren Basis
        # valid_frame_start und valid_frame_stop im Fensterindex entstanden.
        recording = load_recording(self.data_root / relative_path)
        active = active_subcarrier_indices(
            recording.csi.shape[1],
            recording.metadata.bandwidth_mhz,
            recording.metadata.environment_name,
        )
        # Die zeitliche Aufloesung bleibt vollstaendig erhalten. Reduziert wird
        # nur die Frequenzdimension um technisch inaktive Subtraeger.
        # np.abs bildet aus den komplexen CSI-Werten deren Amplitude. Die Phase
        # wird bei Bedarf pro Frame per LRT bereinigt.
        # Die Standardisierung wird erst auf dem ausgeschnittenen Fenster
        # angewendet, damit die zwischengespeicherten Aufnahmen unveraendert
        # bleiben und dieselben Dateien mit anderen Statistiken nutzbar sind.
        active_csi = recording.valid_csi[:, active]
        amplitudes = np.abs(active_csi).astype(
            np.float32, copy=False
        )
        if amplitudes.shape[1] != self.subcarrier_count:
            raise ValueError(
                f"Expected {self.subcarrier_count} active subcarriers in {relative_path}, "
                f"got {amplitudes.shape[1]}"
            )
        phase_lrt = sanitize_phase_lrt(active_csi) if needs_phase else None
        return _PreparedRecording(
            amplitudes=amplitudes if needs_amplitude else None,
            phase_lrt=phase_lrt,
            relative_times=recording.relative_times,
        )

    def _window_features(
        self, prepared: _PreparedRecording, frame_start: int, frame_stop: int
    ) -> np.ndarray:
        """Slice and combine only the configured features for one window."""
        if self.feature_representation == "amplitude":
            assert prepared.amplitudes is not None
            return prepared.amplitudes[frame_start:frame_stop]
        if self.feature_representation == "phase_lrt":
            assert prepared.phase_lrt is not None
            return prepared.phase_lrt[frame_start:frame_stop]
        assert prepared.amplitudes is not None and prepared.phase_lrt is not None
        return np.concatenate(
            (
                prepared.amplitudes[frame_start:frame_stop],
                prepared.phase_lrt[frame_start:frame_stop],
            ),
            axis=1,
        )

    def _get_recording(self, relative_path: str) -> _PreparedRecording:
        """Use a small LRU cache to avoid reloading adjacent file windows."""
        if relative_path in self._recording_cache:
            # pop + erneutes Einfuegen verschiebt den Treffer ans Ende der
            # OrderedDict. Dort steht immer der zuletzt verwendete Eintrag.
            prepared = self._recording_cache.pop(relative_path)
            self._recording_cache[relative_path] = prepared
            return prepared

        prepared = self._prepare_recording(relative_path)
        if self.cache_size > 0:
            self._recording_cache[relative_path] = prepared
            # Bei Ueberschreiten der Groesse wird links der am laengsten nicht
            # verwendete Eintrag entfernt (Least Recently Used, LRU).
            while len(self._recording_cache) > self.cache_size:
                self._recording_cache.popitem(last=False)
        return prepared

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        # PyTorch ruft diese Methode fuer jeden vom DataLoader angeforderten
        # Sampleindex auf.
        row = self.rows[index]
        prepared = self._get_recording(row["relative_path"])
        frame_start = int(row["valid_frame_start"])
        frame_stop = int(row["valid_frame_stop"])
        expected_count = int(row["frame_count"])
        if not 0 <= frame_start < frame_stop <= prepared.relative_times.size:
            raise IndexError(
                f"Invalid frame slice [{frame_start}:{frame_stop}] for "
                f"{row['window_id']} with {prepared.relative_times.size} valid frames"
            )
        if frame_stop - frame_start != expected_count:
            raise ValueError(f"Frame count does not match slice for {row['window_id']}")

        # start ist enthalten, stop ausgeschlossen. Genau dieselbe Slice-
        # Konvention wurde schon beim Erzeugen des Fensterindex verwendet.
        signals = self._window_features(prepared, frame_start, frame_stop)
        if self.normalization_mean is not None and self.normalization_std is not None:
            # Dieselben ausschliesslich aus Training berechneten Parameter
            # werden ohne Neuschaetzung auf alle drei Splits angewendet.
            signals = (signals - self.normalization_mean) / self.normalization_std
        times = prepared.relative_times[frame_start:frame_stop].copy()
        # Jedes Fenster ist eine eigene Sequenz und beginnt deshalb bei t=0.
        times -= times[0]
        delta_times = np.zeros_like(times)
        # Der erste Abstand bleibt 0; danach steht an Position i die seit dem
        # vorherigen Frame vergangene reale Zeit in Sekunden.
        delta_times[1:] = np.diff(times)

        # float32 reduziert Speicherbedarf und entspricht den Modellparametern;
        # Klassenlabels und Sequenzlaengen erwartet PyTorch als long/int64.
        # Read-only Memory-Mapping wird fuer den Batch in einen kleinen,
        # beschreibbaren Fenstertensor kopiert; die Gesamtaufnahme bleibt gemappt.
        signal_tensor = torch.from_numpy(
            np.array(signals, dtype=np.float32, copy=not signals.flags.writeable)
        )
        return {
            "signals": signal_tensor,
            "times": torch.as_tensor(times, dtype=torch.float32),
            "delta_times": torch.as_tensor(delta_times, dtype=torch.float32),
            "length": torch.tensor(expected_count, dtype=torch.long),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
            # Diese Metadaten werden vom Modell ignoriert, bleiben aber fuer
            # receiver- und qualitaetsgetrennte Auswertungen im Batch erhalten.
            "receiver": torch.tensor(int(row["receiver"]), dtype=torch.long),
            "observed_duration": torch.tensor(
                float(row["observed_duration_seconds"]), dtype=torch.float32
            ),
            "window_id": row["window_id"],
            "recording_group_id": row["recording_group_id"],
            "split": row["split"],
        }


def collate_ehunam_windows(
    samples: list[dict[str, torch.Tensor | str]],
) -> dict[str, torch.Tensor | list[str]]:
    """Pad variable-length EHUNAM samples to the longest sequence in a batch."""
    if not samples:
        raise ValueError("Cannot collate an empty EHUNAM batch")
    # signals, times und delta_times besitzen je Sample eine andere erste
    # Dimension. pad_sequence verlaengert sie nur bis zum laengsten Sample des
    # aktuellen Batches; es werden keine Messpunkte interpoliert.
    batch: dict[str, torch.Tensor | list[str]] = {}
    for key in ("signals", "times"):
        sequences = [sample[key] for sample in samples]  # type: ignore[list-item]
        padded = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        # Wie beim Toy-Datensatz wird nach dem echten Ende der letzte gueltige
        # Wert wiederholt. So erzeugt das rechte Padding keinen kuenstlichen
        # Sprung der CSI-Amplitude auf null beziehungsweise der Zeit zurueck.
        for sample_index, sequence in enumerate(sequences):
            length = sequence.shape[0]
            if length < padded.shape[1]:
                padded[sample_index, length:] = sequence[-1]
        batch[key] = padded

    # Wiederholte Zeitwerte bedeuten delta_t = 0. Daher wird delta_times direkt
    # mit null aufgefuellt und nicht mit seinem letzten (echten) Abstand.
    batch["delta_times"] = pad_sequence(
        [sample["delta_times"] for sample in samples],  # type: ignore[list-item]
        batch_first=True,
        padding_value=0.0,
    )
    # Skalare Tensoren brauchen kein Padding und werden entlang einer neuen
    # Batchdimension gestapelt.
    for key in ("length", "label", "receiver", "observed_duration"):
        batch[key] = torch.stack(
            [sample[key] for sample in samples]  # type: ignore[list-item]
        )
    # Textmetadaten bleiben Python-Listen, da sie nur fuer Analyse und
    # Rueckverfolgbarkeit benoetigt und nicht auf die GPU uebertragen werden.
    for key in ("window_id", "recording_group_id", "split"):
        batch[key] = [str(sample[key]) for sample in samples]
    return batch
