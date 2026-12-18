import numpy as np


def add_gaussian_noise(
    x: np.ndarray,
    noise_std: float = 0.1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add Gaussian noise with mean 0 to a 1D or 2D signal."""
    # Eine negative Standardabweichung ist mathematisch nicht sinnvoll.
    if noise_std < 0:
        raise ValueError("noise_std must be greater than or equal to 0")

    rng = np.random.default_rng() if rng is None else rng

    # Das Noise-Array hat dieselbe Shape wie das Eingangssignal.
    noise = rng.normal(0, noise_std, size=x.shape)
    return x + noise
