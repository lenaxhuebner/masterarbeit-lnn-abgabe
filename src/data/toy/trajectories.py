"""
Definition der Klassen-Trajektorien für den Toy-Datensatz.

Diese Datei erzeugt noch keine fertigen Multichannel-Signale.
Stattdessen beschreibt sie, welche Bewegungsparameter jede Klasse hat.

Die eigentliche Signalerzeugung passiert später in generate.py.
"""

CLASS_PARAMETERS = {
    0: {
        "name": "standing",
        "frequency": 0.0,
        "amplitude": 0.05,
        "trend": 0.0,
    },
    1: {
        "name": "walking_slow",
        "frequency": 0.6,
        "amplitude": 1.0,
        "trend": 0.0,
    },
    2: {
        "name": "walking_fast",
        "frequency": 1.2,
        "amplitude": 1.0,
        "trend": 0.0,
    },
    3: {
        "name": "running",
        "frequency": 2.0,
        "amplitude": 1.5,
        "trend": 0.0,
    },
    4: {
        "name": "stairs_up",
        "frequency": 0.8,
        "amplitude": 1.0,
        "trend": 0.15,
    },
    5: {
        "name": "stairs_down",
        "frequency": 0.8,
        "amplitude": 1.0,
        "trend": -0.15,
    },
}


def get_trajectory_params(class_id: int) -> dict:
    """
    Gibt die Bewegungsparameter einer Klasse zurück.

    Parameter
    ----------
    class_id:
        Numerisches Klassenlabel, z.B. 0 für standing oder 3 für running.

    Rückgabe
    --------
    dict:
        Dictionary mit Name, Frequenz, Amplitude und Trend der Klasse.
    """

    # Prüfen, ob die gewünschte Klasse existiert.
    if class_id not in CLASS_PARAMETERS:
        raise ValueError(f"Unknown class_id: {class_id}")

    return CLASS_PARAMETERS[class_id]


def get_class_name(class_id: int) -> str:
    """
    Gibt den lesbaren Klassennamen zurück.

    Beispiel:
    class_id = 3 -> "running"
    """

    params = get_trajectory_params(class_id)
    return params["name"]
