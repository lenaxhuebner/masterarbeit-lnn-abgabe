import numpy as np


SAMPLING_PARAMETERS = {
    "moderate": {
        "dt_min": 0.03,
        "dt_max": 0.2,
        "beta_alpha": 1.5,
        "beta_beta": 5.0,
        "long_gap_probability": 0.0,
    },
    "strong": {
        "dt_min": 0.01,
        "dt_max": 0.45,
        "beta_alpha": 0.7,
        "beta_beta": 3.0,
        "long_gap_probability": 0.12,
    },
    "extreme": {
        "dt_min": 0.005,
        "dt_max": 0.8,
        "beta_alpha": 0.6,
        "beta_beta": 2.8,
        "long_gap_probability": 0.2,
    },
}

# Kontrollierter Sweep ohne separat injizierte Langpausen. Die Beta-Parameter
# bestimmen die Streuung; dt_min und dt_max bestimmen die ungefaehre Messrate.
IRREGULARITY_SWEEP_PARAMETERS = {
    1: {"dt_min": 0.01, "dt_max": 0.14385, "beta_alpha": 8.0, "beta_beta": 8.0},
    2: {"dt_min": 0.01, "dt_max": 0.16647, "beta_alpha": 5.0, "beta_beta": 5.0},
    3: {"dt_min": 0.01, "dt_max": 0.19690, "beta_alpha": 3.0, "beta_beta": 3.0},
    4: {"dt_min": 0.01, "dt_max": 0.24000, "beta_alpha": 2.0, "beta_beta": 2.0},
    5: {"dt_min": 0.01, "dt_max": 0.30579, "beta_alpha": 1.5, "beta_beta": 1.5},
    6: {"dt_min": 0.01, "dt_max": 0.41857, "beta_alpha": 1.0, "beta_beta": 1.0},
    7: {"dt_min": 0.005, "dt_max": 0.54045, "beta_alpha": 0.8, "beta_beta": 0.8},
    8: {"dt_min": 0.005, "dt_max": 0.66167, "beta_alpha": 0.6, "beta_beta": 0.6},
    9: {"dt_min": 0.005, "dt_max": 0.85214, "beta_alpha": 0.4, "beta_beta": 0.4},
}


def regular_time(seq_len: int, duration_seconds: float) -> np.ndarray:
    """Generate equally spaced timestamps for an exact duration."""
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")

    # Start- und Endpunkt sind enthalten. Bei 45 Punkten ueber 3 Sekunden
    # entstehen deshalb 44 identische Zeitabstaende.
    return np.linspace(0.0, duration_seconds, seq_len)


def sweep_irregular_time(
    duration_seconds: float,
    level: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw Beta-distributed gaps until a fixed duration is reached."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")
    if level not in range(10):
        raise ValueError("level must be between 0 and 9")
    if level == 0:
        return regular_time(45, duration_seconds)

    rng = np.random.default_rng() if rng is None else rng
    parameters = IRREGULARITY_SWEEP_PARAMETERS[level]
    interval_count = int(np.ceil(duration_seconds / parameters["dt_min"])) + 1
    beta_values = rng.beta(
        parameters["beta_alpha"],
        parameters["beta_beta"],
        size=interval_count,
    )
    delta_times = parameters["dt_min"] + beta_values * (
        parameters["dt_max"] - parameters["dt_min"]
    )
    cumulative_times = np.cumsum(delta_times)
    interior_times = cumulative_times[cumulative_times < duration_seconds]
    return np.concatenate(
        (np.array([0.0]), interior_times, np.array([duration_seconds]))
    )


def irregular_time(
    seq_len: int | None = None,
    duration_seconds: float | None = None,
    strength: str = "moderate",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate irregular timestamps for a fixed length or fixed duration.

    Exactly one of `seq_len` and `duration_seconds` must be provided.
    `strength` selects moderate, strong, or extremely irregular time gaps.
    """
    if (seq_len is None) == (duration_seconds is None):
        raise ValueError(
            "Provide exactly one of seq_len or duration_seconds"
        )
    if seq_len is not None and seq_len <= 0:
        raise ValueError("seq_len must be greater than 0")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0")
    if strength not in SAMPLING_PARAMETERS:
        raise ValueError(
            f"strength must be one of {sorted(SAMPLING_PARAMETERS)}"
        )

    rng = np.random.default_rng() if rng is None else rng
    parameters = SAMPLING_PARAMETERS[strength]
    dt_min = parameters["dt_min"]
    dt_max = parameters["dt_max"]

    if seq_len is not None:
        # Bei fester Sequenzlaenge wird fuer jeden gespeicherten Messpunkt ein
        # Abstand gezogen. Wie bisher startet die Zeitreihe anschliessend bei 0.
        interval_count = seq_len
    else:
        # Bei fester Dauer ist vorher unbekannt, wie viele Abstaende benoetigt
        # werden. duration / dt_min garantiert eine ausreichend grosse Anzahl.
        interval_count = int(np.ceil(duration_seconds / dt_min)) + 1

    # Die Parameter der Beta-Verteilung steuern, wie stark kurze oder lange
    # Abstaende bevorzugt werden.
    beta_values = rng.beta(
        parameters["beta_alpha"],
        parameters["beta_beta"],
        size=interval_count,
    )
    dt = dt_min + beta_values * (dt_max - dt_min)

    # Strong und extreme ersetzen einzelne Abstaende durch gezielt lange
    # Messpausen. Extreme verwendet dafuer eine hoehere Wahrscheinlichkeit.
    long_gap_probability = parameters["long_gap_probability"]
    if long_gap_probability > 0:
        long_gap_mask = rng.random(interval_count) < long_gap_probability
        dt[long_gap_mask] = rng.uniform(
            low=0.55 * dt_max,
            high=dt_max,
            size=int(long_gap_mask.sum()),
        )

    if seq_len is not None:
        # cumsum wandelt Zeitabstaende in absolute Zeitstempel um.
        # Das Abziehen des ersten Werts setzt den Startpunkt auf 0 Sekunden.
        return np.cumsum(dt) - dt[0]

    # Fuer eine feste Dauer bleiben nur Zeitpunkte vor dem Endzeitpunkt erhalten.
    cumulative_times = np.cumsum(dt)
    interior_times = cumulative_times[cumulative_times < duration_seconds]

    # Start und Ende werden explizit gesetzt. Deshalb besitzen alle Signale
    # dieselbe Dauer, aber je nach gezogenen Abstaenden verschieden viele Punkte.
    return np.concatenate(
        (
            np.array([0.0]),
            interior_times,
            np.array([duration_seconds]),
        )
    )
