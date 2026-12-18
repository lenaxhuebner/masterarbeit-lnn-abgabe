# Experimentarchitektur

Die Module auf dieser Ebene sind datensatzunabhängig:

- `runner.py`: Modellaufbau, Training, Evaluation, Checkpoints und Seed-Aggregation
- `config_runner.py`: JSON-Konfigurationen erkennen, prüfen und an den Runner übergeben
- `splitting.py`: reproduzierbare Train-/Validierungs-/Test-Splits
- `tuning.py`: Hyperparameter-Suche

Ein datensatzspezifischer Adapter liefert dem Runner ein
`ExperimentDatasetBundle`. Dieses enthält das PyTorch-Dataset, Labels, Splits,
Featureanzahl, Klassenzahl und optionale Metadaten. Die einzelnen Samples müssen
die Batch-Felder `signals`, `delta_times`, `length` und `label` bereitstellen.

Nur `runner.py` enthält den eigentlichen Trainingslauf. `config_runner.py` und
`tuning.py` rufen diesen Runner mit unterschiedlichen Einstellungen auf.
Toy- und EHUNAM-Standardpfade sowie CLI-Einstiegspunkte bleiben in den
Unterordnern `toy/` beziehungsweise `ehunam/`.
