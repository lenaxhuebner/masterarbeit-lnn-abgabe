"""End-to-end EHUNAM visualization workflow."""

from pathlib import Path

from src.data.ehunam.loading import discover_recordings, load_recording

from .overview import plot_recording_overview
from .plots import plot_metadata_distribution, plot_sampling_comparison


def create_ehunam_figures(
    data_root: Path = Path("data/raw/ehunam"),
    output_dir: Path = Path("figures/ehunam"),
) -> list[Path]:
    """Create all standard figures and return their PDF paths."""
    # Zuerst nur die kleinen Dateinamen-Metadaten sammeln.
    metadata = discover_recordings(data_root)
    if not metadata:
        raise FileNotFoundError(f"No EHUNAM MAT files found below {data_root}")

    # Fuer die Standarduebersicht reicht pro Aufnahmeart eine repraesentative
    # Datei. So werden nicht versehentlich alle 21 GB CSI-Daten geladen.
    representatives = {}
    for sampling in ("regular", "irregular"):
        candidate = next((item for item in metadata if item.sampling == sampling), None)
        if candidate is not None:
            representatives[sampling] = load_recording(candidate.path)
    if not representatives:
        raise ValueError("No regular or irregular EHUNAM recordings found")

    # Metadaten- und Samplingvergleich werden zuerst erzeugt; danach folgen die
    # beiden detaillierten Einzelaufnahmen im gleichen Ausgabeordner.
    output_paths = [
        plot_metadata_distribution(metadata, output_dir / "metadata_distribution.pdf"),
        plot_sampling_comparison(representatives, output_dir / "sampling_comparison.pdf"),
    ]
    for sampling, recording in representatives.items():
        output_paths.append(
            plot_recording_overview(
                recording, output_dir / f"csi_{sampling}_example.pdf"
            )
        )
    return output_paths
