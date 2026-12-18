"""Create a neutral time-based EHUNAM window manifest before data splitting."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .loading import timestamp_validity_mask
from .preprocessing import DEFAULT_PROCESSED_ROOT, processed_recording_paths
from .splitting import read_manifest, recording_group_metadata


DEFAULT_INPUT_PATH = Path(
    "data/manifests/ehunam/har_irregular_single_label_sets_05_06.csv"
)
DEFAULT_DATA_ROOT = Path("data/raw/ehunam")
DEFAULT_OUTPUT_PATH = Path(
    "data/manifests/ehunam/har_irregular_single_label_sets_05_06_windows_1s.csv"
)
# Ein Fenster dauert standardmaessig eine Sekunde. Ohne explizite Schrittweite
# wird auch der Abstand zwischen zwei Fensterstarts auf eine Sekunde gesetzt.
DEFAULT_WINDOW_SECONDS = 1.0
# Einzelne EHUNAM-Dateien enden mit einem offensichtlich fehlerhaften Zeitwert,
# der mehrere hundert Millionen Sekunden vom vorherigen Frame entfernt liegt.
# Reale Unregelmaessigkeiten (im Datensatz bis gut drei Sekunden) bleiben bei
# dieser konservativen Grenze vollstaendig erhalten.
MAX_PLAUSIBLE_TIMESTAMP_GAP_SECONDS = 60.0
# Diese Angaben werden vor dem Split benoetigt, damit jedes Fenster eindeutig
# auf Aufnahme, Person und Aktivitaet verweist.
REQUIRED_INPUT_FIELDS = frozenset(
    {
        "relative_path",
        "recording_group_id",
        "receiver",
        "subject",
        "activity",
    }
)
WINDOW_FIELDS = [
    # Identifikation und Herkunft des Fensters
    "window_id",
    "relative_path",
    "recording_group_id",
    "sampling",
    "set",
    "receiver",
    "subject",
    "activity",
    # Nominelle Zeitgrenzen und Position im bereinigten Framearray
    "window_index",
    "window_start_seconds",
    "window_end_seconds",
    "valid_frame_start",
    "valid_frame_stop",
    "frame_count",
    # Tatsaechlich im Fenster beobachtete Zeiten und Abtastungsqualitaet
    "first_frame_time_seconds",
    "last_frame_time_seconds",
    "observed_duration_seconds",
    "median_delta_t_ms",
    "max_delta_t_ms",
]


def load_relative_times(
    path: str | Path,
    cached_path: str | Path | None = None,
) -> np.ndarray:
    """Load cached times when available, otherwise clean raw ``TimeStamp``."""
    if cached_path is not None and Path(cached_path).exists():
        relative_times = np.asarray(
            np.load(cached_path, mmap_mode="r", allow_pickle=False),
            dtype=np.float64,
        )
    else:
        path = Path(path)
        # variable_names verhindert, dass fuer den Index die grosse komplexe
        # CSI-Matrix in den Arbeitsspeicher geladen wird.
        data = loadmat(path, variable_names=["TimeStamp"], simplify_cells=True)
        if "TimeStamp" not in data:
            raise ValueError(f"Missing EHUNAM field TimeStamp in {path}")
        # MATLAB speichert TimeStamp meist als Spaltenvektor. reshape(-1) macht
        # daraus unabhaengig von der Ausgangsform ein eindimensionales Array.
        timestamps = np.asarray(data["TimeStamp"], dtype=np.float64).reshape(-1)
        # Dieselbe Gueltigkeitsmaske wie im eigentlichen Loader verwenden. Somit
        # beziehen sich Fensterindex und spaeter geladene CSI-Frames auf dieselbe
        # bereinigte Sequenz.
        valid_timestamps = timestamps[timestamp_validity_mask(timestamps)]
        if valid_timestamps.size == 0:
            return valid_timestamps
        # Alle Fenstergrenzen beziehen sich auf den Beginn der jeweiligen Datei.
        relative_times = valid_timestamps - valid_timestamps[0]

    implausible = np.flatnonzero(
        np.diff(relative_times) > MAX_PLAUSIBLE_TIMESTAMP_GAP_SECONDS
    )
    if implausible.size:
        relative_times = relative_times[: int(implausible[0]) + 1]
    return relative_times


def create_time_windows(
    relative_times: np.ndarray,
    window_seconds: float,
    *,
    stride_seconds: float | None = None,
    include_partial: bool = False,
    minimum_frames: int = 2,
) -> list[dict[str, int | float]]:
    """Return frame slices for half-open windows ``[start, end)`` in seconds."""
    # Nicht die Framezahl legt die Fensterdauer fest, sondern die Messzeit.
    # Deshalb duerfen zwei 1-s-Fenster unterschiedlich viele Frames enthalten.
    times = np.asarray(relative_times, dtype=np.float64).reshape(-1)
    # Ohne Vorgabe entstehen nicht ueberlappende Fenster. Eine kleinere
    # Schrittweite wuerde spaeter ueberlappende Fenster ermoeglichen.
    stride = window_seconds if stride_seconds is None else stride_seconds
    if window_seconds <= 0 or stride <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")
    if minimum_frames < 1:
        raise ValueError("minimum_frames must be positive")
    if times.size == 0:
        return []
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("relative_times must be finite and strictly increasing")

    recording_duration = float(times[-1])
    if include_partial:
        # Der letzte Start darf noch innerhalb der gemessenen Zeit liegen.
        window_count = int(np.floor(recording_duration / stride)) + 1
    elif recording_duration + 1e-12 >= window_seconds:
        # Nur Fenster aufnehmen, deren nominelles Ende von der Aufnahme
        # vollstaendig abgedeckt wird.
        # Beispiel: Bei 60 s Aufnahmedauer und 1-s-Fenstern ist 59 s der
        # letzte erlaubte Start; das zugehoerige Fenster endet bei 60 s.
        last_start = recording_duration - window_seconds
        window_count = int(np.floor((last_start + 1e-12) / stride)) + 1
    else:
        window_count = 0

    windows: list[dict[str, int | float]] = []
    for candidate_index in range(window_count):
        start_seconds = candidate_index * stride
        end_seconds = start_seconds + window_seconds
        # searchsorted sucht in der sortierten Zeitachse den ersten Frame ab
        # der Startzeit. Das funktioniert auch bei unregelmaessiger Abtastung.
        frame_start = int(np.searchsorted(times, start_seconds, side="left"))
        # Das Ende ist exklusiv. Ein Frame exakt auf der Grenze gehoert damit
        # nur zum folgenden Fenster und wird bei stride == window nie doppelt.
        frame_stop = int(np.searchsorted(times, end_seconds, side="left"))
        frame_stop = min(frame_stop, times.size)
        # Python-Slices verwenden ebenfalls [start:stop), daher ist die Anzahl
        # der enthaltenen Frames einfach stop minus start.
        frame_count = frame_stop - frame_start
        if frame_count < minimum_frames:
            continue

        window_times = times[frame_start:frame_stop]
        # delta_t wird nur fuer die Qualitaetskennzahlen der CSV berechnet. Die
        # originalen frameweisen delta_times entstehen spaeter im Dataset.
        delta_times_ms = np.diff(window_times) * 1000.0
        windows.append(
            {
                "window_index": candidate_index,
                "window_start_seconds": start_seconds,
                "window_end_seconds": end_seconds,
                # Diese beiden Grenzen sind direkt auf recording.valid_csi und
                # recording.relative_times anwendbar: start inklusiv, stop exklusiv.
                "valid_frame_start": frame_start,
                "valid_frame_stop": frame_stop,
                "frame_count": frame_count,
                "first_frame_time_seconds": float(window_times[0]),
                "last_frame_time_seconds": float(window_times[-1]),
                "observed_duration_seconds": float(window_times[-1] - window_times[0]),
                "median_delta_t_ms": float(np.median(delta_times_ms)),
                "max_delta_t_ms": float(np.max(delta_times_ms)),
            }
        )
    return windows


def create_window_rows(
    manifest_rows: list[dict[str, str]],
    data_root: str | Path,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    *,
    processed_root: str | Path | None = None,
    stride_seconds: float | None = None,
    include_partial: bool = False,
    minimum_frames: int = 2,
    show_progress: bool = False,
) -> list[dict[str, str | int | float]]:
    """Expand every receiver-file row into time-window rows."""
    if not manifest_rows:
        return []
    missing = REQUIRED_INPUT_FIELDS.difference(manifest_rows[0])
    if missing:
        raise ValueError("Recording manifest is missing columns: " + ", ".join(sorted(missing)))

    # Alle Receiver-Dateien einer Aufnahme muessen dieselbe Person und
    # Aktivitaet beschreiben. Die eigentliche Splitzuordnung erfolgt spaeter.
    recording_group_metadata(manifest_rows)
    data_root = Path(data_root)
    result: list[dict[str, str | int | float]] = []
    total_files = len(manifest_rows)
    # Jede Manifestzeile entspricht einer Receiver-Datei. Aus ihr entstehen
    # mehrere Fensterzeilen, ohne CSI-Daten zu kopieren.
    for file_index, manifest_row in enumerate(manifest_rows, start=1):
        if show_progress and (file_index == 1 or file_index % 10 == 0):
            print(f"Reading timestamps: {file_index}/{total_files}")
        cached_times_path = None
        if processed_root is not None:
            _, cached_times_path = processed_recording_paths(
                manifest_row["relative_path"], processed_root
            )
        relative_times = load_relative_times(
            data_root / manifest_row["relative_path"], cached_times_path
        )
        windows = create_time_windows(
            relative_times,
            window_seconds,
            stride_seconds=stride_seconds,
            include_partial=include_partial,
            minimum_frames=minimum_frames,
        )
        for window in windows:
            window_index = int(window["window_index"])
            # Receiver ist Bestandteil der ID, weil jede Receiver-Datei vorerst
            # ein eigenes Sample bildet. Die gemeinsame recording_group_id
            # bleibt zur spaeteren Leakage-Kontrolle erhalten.
            window_id = (
                f"{manifest_row['recording_group_id']}|rx={manifest_row['receiver']}|"
                f"window={window_index:04d}"
            )
            result.append(
                {
                    # Metadaten aus dem Aufnahme-Manifest werden unveraendert an
                    # jedes Fenster dieser Receiver-Datei weitergereicht.
                    "window_id": window_id,
                    "relative_path": manifest_row["relative_path"],
                    "recording_group_id": manifest_row["recording_group_id"],
                    "sampling": manifest_row.get("sampling", ""),
                    "set": manifest_row.get("set", ""),
                    "receiver": manifest_row["receiver"],
                    "subject": manifest_row["subject"],
                    "activity": manifest_row["activity"],
                    **window,
                }
            )
    if show_progress and total_files:
        print(f"Reading timestamps: {total_files}/{total_files}")
    return result


def write_window_manifest(
    rows: list[dict[str, str | int | float]], output_path: str | Path
) -> Path:
    """Write the lightweight window index without copying raw sensor data."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Die CSV ist nur ein leichter Index. Die Slices verweisen weiterhin auf
    # die unveraenderten MAT-Rohdateien unter data/raw/ehunam.
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def summary_lines(rows: list[dict[str, str | int | float]]) -> list[str]:
    """Summarize window and frame counts for a quick plausibility check."""
    if rows and "split" not in rows[0]:
        counts = Counter(str(row["activity"]) for row in rows)
        frame_counts = np.asarray(
            [row["frame_count"] for row in rows], dtype=float
        )
        return [
            f"all: windows={len(rows)}, per_activity={dict(sorted(counts.items()))}, "
            f"frames median={np.median(frame_counts):.0f}, "
            f"range={frame_counts.min():.0f}-{frame_counts.max():.0f}"
        ]
    lines = []
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        # Die Klassenzahl macht sofort sichtbar, falls beim Fensterbau eine
        # Aktivitaet oder ein Split unerwartet unterrepraesentiert ist.
        counts = Counter(str(row["activity"]) for row in selected)
        frame_counts = np.asarray([row["frame_count"] for row in selected], dtype=float)
        if frame_counts.size:
            frame_text = (
                f"frames median={np.median(frame_counts):.0f}, "
                f"range={frame_counts.min():.0f}-{frame_counts.max():.0f}"
            )
        else:
            frame_text = "no frames"
        lines.append(
            f"{split}: windows={len(selected)}, per_activity={dict(sorted(counts.items()))}, "
            f"{frame_text}"
        )
    return lines


def main() -> None:
    # main verbindet die wiederverwendbaren Funktionen mit einem Aufruf ueber
    # ``python -m src.data.ehunam.windowing``.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument(
        "--stride-seconds",
        type=float,
        default=None,
        help="Defaults to the window length, producing non-overlapping windows.",
    )
    parser.add_argument("--minimum-frames", type=int, default=2)
    parser.add_argument("--include-partial", action="store_true")
    args = parser.parse_args()

    # 1. Neutrales Aufnahme-Manifest lesen.
    manifest_rows, _ = read_manifest(args.input)
    # 2. Zeitbasierte Fenster fuer alle darin enthaltenen Receiver erzeugen.
    window_rows = create_window_rows(
        manifest_rows,
        args.data_root,
        args.window_seconds,
        processed_root=args.processed_root,
        stride_seconds=args.stride_seconds,
        include_partial=args.include_partial,
        minimum_frames=args.minimum_frames,
        show_progress=True,
    )
    # 3. Den kleinen Index speichern und seine Verteilung ausgeben.
    write_window_manifest(window_rows, args.output)
    print(f"Saved {len(window_rows)} windows to: {args.output}")
    for line in summary_lines(window_rows):
        print(line)


if __name__ == "__main__":
    main()
