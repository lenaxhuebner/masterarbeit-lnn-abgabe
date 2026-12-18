# NFS-Fi

Die Rohdaten werden ohne zeitliche Interpolation in zufällig lesbare NumPy-
Shards überführt. Aus den zwei CSI-Strömen mit je 117 Subcarriern wird wie in
der offiziellen Pipeline das konjugierte Verhältnis gebildet. Gespeichert
werden RSSI, logarithmische Verhältnisamplitude sowie Kosinus und Sinus der
Verhältnisphase. Echte Zeitstempel bleiben separat erhalten. Personen, die
gleichzeitig aufgezeichnet wurden, bleiben gemeinsam im Test-Holdout. Von jeder
übrigen Person und Aktivitätsklasse werden vollständige Samples reproduzierbar
ungefähr 90/10 in Training und Validierung aufgeteilt.

```bash
PYTHONPATH=. .venv/bin/python -m src.data.nfs_fi.preprocessing
PYTHONPATH=. .venv/bin/python -m src.data.nfs_fi.splitting
PYTHONPATH=. .venv/bin/python -m src.data.nfs_fi.normalization \
  data/manifests/nfs_fi/group_test_sample_validation_90_10/fold_test_group_36_37.csv
```

Ein Pilotlauf ohne Testauswertung:

```bash
PYTHONPATH=. .venv/bin/python -m src.experiments.nfs_fi.run \
  configs/nfs_fi/pilot_mlp_lstm_group36_37_settings.json --no-test
```

Der CfC-Pilot verwendet denselben Split, dieselbe Hidden Size und ebenfalls
keine Testauswertung:

```bash
PYTHONPATH=. .venv/bin/python -m src.experiments.nfs_fi.run \
  configs/nfs_fi/pilot_mlp_cfc_group36_37_settings.json --no-test
```

Der CfC-Bestätigungslauf übernimmt das finale EHUNAM-Budget mit maximal 100
Epochen und einer Early-Stopping-Patience von 15. Der Testsplit bleibt auch
hier deaktiviert:

```bash
PYTHONPATH=. .venv/bin/python -m src.experiments.nfs_fi.run \
  configs/nfs_fi/confirm_mlp_cfc_group36_37_100epochs_settings.json --no-test
```

Die verbleibenden CfC-Seeds und die LSTM-Bestätigung mit demselben Budget
lassen sich nacheinander als Wochenend-Queue ausführen:

```bash
bash scripts/run_nfs_fi_weekend_confirmation.sh
```

Der umgebungsstratifizierte Cross-Subject-Versuch verteilt die 19 intakten
Aufnahmegruppen auf fünf Test-Falten. Jede Person kommt genau einmal im Test
vor und jede Falte enthält Testpersonen aus allen drei Umgebungen. Training und
Test enthalten damit dieselben Umgebungen, aber keine gemeinsamen Personen.
Die Validierung wird weiterhin sampleweise 90/10 aus den Nicht-Testpersonen
gebildet. Nach Erzeugung der Manifeste kann der Vergleich so ausgeführt werden:

```bash
PYTHONPATH=. .venv/bin/python -m src.data.nfs_fi.stratified_splitting
bash scripts/run_nfs_fi_stratified_cross_subject_after_loso.sh <LOSO-QUEUE-PID>
```
