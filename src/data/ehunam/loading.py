"""Safe, selective loading of EHUNAM MATLAB-v5 recordings.

The source arrays are kept unchanged. Invalid timestamps are exposed through a
mask so callers can decide how to handle the affected frames.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class EHUNAMMetadata:
    """Metadata encoded in an EHUNAM recording filename and MAT variables."""

    # EHUNAM verteilt Metadaten auf Dateinamen und MATLAB-Variablen. Diese
    # Struktur fuehrt beide Quellen zusammen, ohne die Rohdatei zu veraendern.
    path: Path
    sampling: str
    environment: str
    subject: str
    receiver_from_filename: int
    activity: str
    bandwidth_mhz: float | None = None
    receiver: int | None = None
    subcarriers: int | None = None
    environment_name: str | None = None


@dataclass(frozen=True)
class EHUNAMRecording:
    """Raw numerical fields and timestamp validity information."""

    # CSI hat die Form (Frames, Subtraeger); alle anderen Arrays beziehen sich
    # ueber ihre erste Dimension auf dieselben Frames.
    metadata: EHUNAMMetadata
    csi: np.ndarray
    timestamps: np.ndarray
    rssi: np.ndarray
    valid_timestamp_mask: np.ndarray

    @property
    def invalid_timestamp_indices(self) -> np.ndarray:
        """Indices of non-finite, negative or non-increasing timestamps."""
        return np.flatnonzero(~self.valid_timestamp_mask)

    @property
    def valid_frame_indices(self) -> np.ndarray:
        """Indices mapping every cleaned frame back to the raw recording."""
        # Der Index wird spaeter wichtig, um CSI, RSSI und weitere Sensordaten
        # auch nach der Zeitbereinigung exakt demselben Frame zuzuordnen.
        return np.flatnonzero(self.valid_timestamp_mask)

    @property
    def valid_csi(self) -> np.ndarray:
        """Return a filtered view/copy containing chronologically valid frames."""
        return self.csi[self.valid_timestamp_mask]

    @property
    def valid_timestamps(self) -> np.ndarray:
        """Return timestamps after applying the shared frame mask."""
        return self.timestamps[self.valid_timestamp_mask]

    @property
    def relative_times(self) -> np.ndarray:
        """Return valid timestamps in seconds, starting at zero."""
        timestamps = self.valid_timestamps
        if timestamps.size == 0:
            return timestamps.copy()
        # Der absolute Startwert ist fuer das Modell bedeutungslos. Durch das
        # Abziehen bleiben nur die innerhalb der Aufnahme vergangenen Zeiten.
        return timestamps - timestamps[0]

    @property
    def delta_times(self) -> np.ndarray:
        """Return one elapsed-time value in seconds for every valid frame."""
        times = self.relative_times
        delta_times = np.zeros_like(times)
        if times.size > 1:
            # delta_times[i] ist die seit Frame i-1 vergangene Zeit. Der erste
            # Frame erhaelt 0, weil innerhalb der Aufnahme kein Vorgaenger
            # existiert. Damit haben CSI und delta_times dieselbe Laenge.
            delta_times[1:] = np.diff(times)
        return delta_times

    @property
    def valid_rssi(self) -> np.ndarray:
        """Return RSSI values aligned with the valid CSI frames."""
        return self.rssi[self.valid_timestamp_mask]


def parse_recording_path(path: str | Path) -> EHUNAMMetadata:
    """Parse stable fields from an EHUNAM HAR filename."""
    path = Path(path)
    # Beispiel: MC1_01A_3_HAR_b_J_#_#_01.mat
    #              Umgebung ^    ^ ^
    #                   Receiver | Aktivitaet
    #                          Person
    parts = path.stem.split("_")
    if len(parts) < 7 or parts[3] != "HAR":
        raise ValueError(f"Not a supported EHUNAM HAR filename: {path.name}")
    return EHUNAMMetadata(
        path=path,
        sampling=path.parent.name,
        environment=parts[1],
        receiver_from_filename=int(parts[2]),
        subject=parts[4],
        activity=parts[5],
    )


def discover_recordings(root: str | Path) -> list[EHUNAMMetadata]:
    """Read filename metadata for all recordings without loading CSI data."""
    # Der Scan bleibt dadurch auch fuer die rund 21 GB unregelmaessiger Daten
    # schnell: Keine der grossen CSI-Matrizen wird hier in den Speicher geladen.
    return [
        parse_recording_path(path)
        for path in sorted(Path(root).glob("*/*.mat"))
    ]


def timestamp_validity_mask(timestamps: np.ndarray) -> np.ndarray:
    """Mark finite, non-negative timestamps that preserve strict chronology."""
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    # Die erste Stufe entfernt offensichtliche Mess-/Exportfehler.
    valid = np.isfinite(timestamps) & (timestamps >= 0)
    last_valid: float | None = None
    # Gegen den letzten *gueltigen* Wert vergleichen. So macht ein einzelner
    # fehlerhafter Frame nicht automatisch alle nachfolgenden Frames ungueltig.
    for index, timestamp in enumerate(timestamps):
        if not valid[index]:
            continue
        if last_valid is not None and timestamp <= last_valid:
            valid[index] = False
            continue
        last_valid = float(timestamp)
    return valid


def _optional_scalar(data: dict, key: str, cast):
    """Read an optional MATLAB scalar and normalize its Python type."""
    if key not in data or np.asarray(data[key]).size == 0:
        return None
    return cast(np.asarray(data[key]).reshape(-1)[0])


def active_subcarrier_indices(
    subcarrier_count: int,
    bandwidth_mhz: float | None,
    environment_name: str | None = None,
) -> np.ndarray:
    """Return informative CSI columns using EHUNAM's reference masks.

    The masks are the zero-based Python equivalents of ``Subcarrier.m`` from
    the EHUNAM authors. A 56-column 20-MHz recording is already reduced.
    """
    if subcarrier_count == 56 and bandwidth_mhz == 20:
        return np.arange(subcarrier_count, dtype=np.int64)

    if subcarrier_count == 64 and bandwidth_mhz == 20:
        # MATLAB: [1 2 3 4 33 62 63 64]
        removed = np.array([0, 1, 2, 3, 32, 61, 62, 63])
    elif subcarrier_count == 256 and bandwidth_mhz == 80:
        if environment_name == "Industrial Laboratory":
            # MATLAB carrier_remove80B. This case is relevant to MC3.
            removed = np.r_[
                0:6,
                32,
                59:70,
                96,
                123:134,
                160,
                187:198,
                224,
                251:256,
            ]
        else:
            # MATLAB carrier_remove80A. This is the mask used by MC1/EHUNAM HAR.
            removed = np.r_[0:6, 127:131, 251:256]
    else:
        raise ValueError(
            "Unsupported EHUNAM subcarrier layout: "
            f"{subcarrier_count} columns at {bandwidth_mhz} MHz"
        )

    active = np.ones(subcarrier_count, dtype=bool)
    active[removed] = False
    return np.flatnonzero(active)


def load_recording(path: str | Path) -> EHUNAMRecording:
    """Load relevant variables while deliberately excluding MATLAB ``Date``."""
    path = Path(path)
    # Insbesondere ``Date`` nicht laden: Das enthaltene MATLAB-datetime-Objekt
    # kann von scipy nicht verlaesslich dekodiert werden.
    fields = [
        "CSI", "RSSI", "TimeStamp", "Activity", "People", "Rx", "BW",
        "Subcarriers", "Enviroment",
    ]
    data = loadmat(path, variable_names=fields, simplify_cells=True)
    missing = {"CSI", "TimeStamp", "RSSI"}.difference(data)
    if missing:
        raise ValueError(f"Missing EHUNAM fields in {path}: {sorted(missing)}")

    # MATLAB-Spaltenvektoren werden fuer die Python-Pipeline auf (Frames,)
    # reduziert. Die komplexe CSI-Matrix bleibt unveraendert komplexwertig.
    csi = np.asarray(data["CSI"])
    timestamps = np.asarray(data["TimeStamp"], dtype=np.float64).reshape(-1)
    rssi = np.asarray(data["RSSI"], dtype=np.float64).reshape(-1)
    if csi.ndim != 2 or csi.shape[0] != timestamps.size:
        raise ValueError(
            f"Inconsistent EHUNAM shapes in {path}: CSI={csi.shape}, "
            f"TimeStamp={timestamps.shape}"
        )
    if rssi.size != timestamps.size:
        raise ValueError(
            f"Inconsistent EHUNAM shapes in {path}: RSSI={rssi.shape}, "
            f"TimeStamp={timestamps.shape}"
        )

    # Activity und People stehen sowohl im Namen als auch in der MAT-Datei.
    # Die Datei ist primaer; der Dateiname dient als robuster Fallback.
    filename_metadata = parse_recording_path(path)
    metadata = EHUNAMMetadata(
        path=path,
        sampling=filename_metadata.sampling,
        environment=filename_metadata.environment,
        receiver_from_filename=filename_metadata.receiver_from_filename,
        subject=str(_optional_scalar(data, "People", str) or filename_metadata.subject),
        activity=str(_optional_scalar(data, "Activity", str) or filename_metadata.activity),
        bandwidth_mhz=_optional_scalar(data, "BW", float),
        receiver=_optional_scalar(data, "Rx", int),
        subcarriers=_optional_scalar(data, "Subcarriers", int),
        environment_name=_optional_scalar(data, "Enviroment", str),
    )
    return EHUNAMRecording(
        metadata, csi, timestamps, rssi, timestamp_validity_mask(timestamps)
    )
