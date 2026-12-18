"""Backward-compatible imports for the EHUNAM loader.

New code should import from :mod:`src.data.ehunam.loading`.
"""

# Alte Importe wie ``from ...io import load_recording`` funktionieren dadurch
# weiter, waehrend die Implementierung nur einmal in loading.py gepflegt wird.
from .loading import (
    EHUNAMMetadata,
    EHUNAMRecording,
    active_subcarrier_indices,
    discover_recordings,
    load_recording,
    parse_recording_path,
    timestamp_validity_mask,
)

__all__ = [
    "EHUNAMMetadata",
    "EHUNAMRecording",
    "active_subcarrier_indices",
    "discover_recordings",
    "load_recording",
    "parse_recording_path",
    "timestamp_validity_mask",
]
