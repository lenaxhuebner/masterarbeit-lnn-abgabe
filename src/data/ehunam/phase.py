"""Frame-wise CSI phase sanitization without temporal smoothing."""

import numpy as np


def sanitize_phase_lrt(csi: np.ndarray) -> np.ndarray:
    """Apply the published linear-regression transformation to CSI phases.

    Each frame is processed independently.  The phase is unwrapped along the
    subcarrier axis, a least-squares line ``slope * k + offset`` is fitted, and
    that line is removed.  No operation mixes different frames, so the
    original irregular sampling and all timestamps remain unchanged.
    """
    csi = np.asarray(csi)
    if csi.ndim != 2:
        raise ValueError("CSI must have shape (frames, subcarriers)")
    if csi.shape[1] < 2:
        raise ValueError("At least two subcarriers are required")
    if not np.iscomplexobj(csi):
        raise ValueError("CSI must contain complex values")

    phase = np.unwrap(np.angle(csi), axis=1)
    carrier_indices = np.arange(1, csi.shape[1] + 1, dtype=np.float64)
    centered_indices = carrier_indices - carrier_indices.mean()
    denominator = np.sum(centered_indices**2)

    phase_means = phase.mean(axis=1, keepdims=True)
    slopes = np.sum(
        (phase - phase_means) * centered_indices[None, :], axis=1, keepdims=True
    ) / denominator
    offsets = phase_means - slopes * carrier_indices.mean()
    sanitized = phase - slopes * carrier_indices[None, :] - offsets
    if not np.all(np.isfinite(sanitized)):
        raise ValueError("Phase sanitization produced non-finite values")
    return sanitized.astype(np.float32, copy=False)
