# EHUNAM-Experimente

`run.py` verbindet den EHUNAM-Dataset-Adapter mit dem gemeinsamen
Experiment-Runner. Jeder zeitliche Klassifikator wird mit einem CNN- oder
MLP-Frame-Encoder kombiniert.

Fuer neue Experimente wird ausschliesslich das gemeinsame
Subject-Holdout-/LOSO-Protokoll verwendet:

1. Eine Person bildet vollstaendig den Testsplit.
2. Die Aufnahmegruppen der anderen Personen werden etwa 80/20 in Training und
   Validierung aufgeteilt.
3. Die Validierung steuert Early Stopping und Checkpoint-Auswahl.
4. Der beste Checkpoint wird auf der zurueckgehaltenen Person getestet.

Vor dem Training werden Fold-Manifeste und train-only Normalisierungen erzeugt:

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.loso
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.normalization --loso
```

Ein schneller Modellversuch verwendet nur eine Testperson:

```bash
PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run loso \
  --test-subject f \
  --settings configs/ehunam/pilot_mlp_lstm_hidden39_layers2_settings.json \
  --results-dir results/ehunam/runs/subject_holdout_f/mlp_lstm_hidden39_layers2
```

Ohne `--test-subject` werden alle sieben Folds ausgefuehrt und die
Testmetriken gleichgewichtet ueber Personen zusammengefasst:

```bash
PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run loso \
  --settings configs/ehunam/pilot_mlp_lstm_hidden39_layers2_settings.json \
  --results-dir results/ehunam/runs/loso/mlp_lstm_hidden39_layers2
```

Vorbereitete Amplituden und Zeitachsen liegen als speicherabbildbare NPY-Dateien
unter `data/processed/ehunam`. Pro Fold werden ausschließlich aus dem
Trainingssplit 241 Mittelwerte und Standardabweichungen berechnet. Dieselben
Werte werden anschließend auf Training, Validierung und Test angewendet;
Zeitpunkte und `delta_times` bleiben unverändert.
