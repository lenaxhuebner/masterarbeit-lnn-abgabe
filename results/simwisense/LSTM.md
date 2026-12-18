# SiMWiSense mit dem vorhandenen MLP–LSTM

## Prüfung über drei Trainingsseeds

Der Vergleich mit unveränderter Konfiguration und den Trainingsseeds
42, 43 und 44 ist abgeschlossen. Der fertige Seed42 (Accuracy91,4113 %, Macro-F1
90,8998 %; 100 Epochen, bester Checkpoint87) wird übernommen. Seeds 43 und 44
wurden nacheinander ausgeführt, um GPU- und Arbeitsspeicher nicht mehrfach zu belegen.
Nur Initialisierung, Dropout und Batchreihenfolge ändern sich; der gespeicherte
Datensplit bleibt für alle Seeds gleich. Keine zusätzliche Datenvorverarbeitung.

```bash
cat results/simwisense/lstm_three_seeds/status.json
tail -f results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed43/train.log
```

Queue: `scripts/queue_simwisense_lstm_seeds.py`. Die Ergebnisdatei `results/simwisense/lstm_three_seeds/summary.json` enthält die einzelnen
Ergebnisse sowie Mittelwerte und Stichprobenstandardabweichungen über drei
Seeds. Der mehrfach betrachtete Testsplit wird dadurch nicht zu einer neuen,
unabhängigen Abschlussprüfung. CfC und Paketverlustversuche sind nachgelagerte
Vergleiche; diese Queue startet ausschließlich die LSTM-Seeds.

## Längeres Training ohne neue Vorverarbeitung

Trainingskonfiguration: **Lernrate 0,001, maximal 100 Epochen,
EarlyStopping patience20/min_delta0,001**. Architektur, Seed42, unveränderte
Eingabewerte und dieselben Train-/Val-/Test-CSVs werden beibehalten.
Keine Standardisierung, Filterung oder sonstige neue Datenvorverarbeitung.
Der beste Checkpoint wird ausschließlich nach Validierungsverlust ausgewählt.
ReduceLROnPlateau bleibt wie bisher aktiv (patience15, factor0,5,
min_delta0,0001, min_lr0,0001). Frühere Laufverzeichnisse bleiben erhalten.

```bash
tail -f results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed42/train.log
cat results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr001_ep100_pat20_seed42/status.json
```

Startkommando, Prozess-ID und SHA256 des Runners stehen in `process.json`;
`runner_snapshot.py` enthält dessen Stand beim Start.

## Folgelauf mit kleinerer Lernrate

Abgeschlossen nach15 Epochen durch EarlyStopping, bester Checkpoint Epoche5:
Test-Accuracy73,0418 %, Macro-F1 72,9366 % auf denselben19.712 Testfenstern.

Dieser Lauf verwendet **Lernrate 0,0015 und maximal 100 Epochen**.
Architektur, Seed42, Daten und alle drei Split-CSVs sind unverändert;
auch die bisherige EarlyStopping-Regel (Val-Loss, min_delta0,05/patience10)
bleibt aktiv. Die tatsächliche Laufdauer kann deshalb unter100 Epochen liegen.
Modellauswahl ausschließlich nach Validierungsverlust. Keine neue Skalierung.
Dieser Folgelauf wird getrennt vom ersten Lauf gespeichert:

```bash
tail -f results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr0015_ep100_seed42/train.log
cat results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr0015_ep100_seed42/status.json
```

Startkommando (erst nach Wahl eines neuen Laufverzeichnisses erneut ausführen):

```bash
.venv/bin/python -u scripts/run_simwisense_lstm.py --learning-rate 0.0015 --max-epochs 100 --run-dir results/simwisense/runs/Classroom_m1_242_mlp_lstm_lr0015_ep100_seed42
```

## Erster Lauf mit CNN-Trainingsparametern

**Abgeschlossen:** 15 Epochen, ausgewählter Checkpoint aus Epoche15.
Test-Accuracy **32,8987 %**, Macro-F1 **29,6902 %**, Weighted-F1 **27,9632 %**.
Training einschließlich Test dauerte nach dem Laden rund40 Sekunden.
Die CNN-Referenz erreicht97,7577 % Accuracy; die Differenz beträgt
−64,8590 Prozentpunkte auf exakt denselben19.712 Testfenstern.
Dieser erste Lauf mit der übernommenen CNN-Lernrate0,01 ist keine abgestimmte
LSTM-Baseline. Vor einer Aussage zur grundsätzlichen Eignung des LSTM wären
Lernrate und Trainingsdauer anhand der Validierungsdaten abzustimmen.

Dieser Lauf ersetzt das CNN durch die bestehende Architektur
aus `configs/gjwifi/e1_mlp_lstm_t04_loso_seed1_settings.json`. Das CNN-Ergebnis
und dessen Checkpoint werden nicht überschrieben.

- Runner: `scripts/run_simwisense_lstm.py`, Projektumgebung `.venv` (PyTorch).
- Lauf: `results/simwisense/runs/Classroom_m1_242_mlp_lstm_seed42`.
- Eingabe: dieselben 50 Pakete × 242 komplexen Unterträger pro Fenster.
  Nur die beiden Merkmalsachsen werden zu 484 Real-/Imaginärwerten vereinigt;
  die Zeitachse bleibt vollständig erhalten. Keine zusätzliche Normalisierung,
  Filterung, Interpolation oder zeitliche Verdichtung.
- Vorhandener Paketencoder: MLP mit zwei Schichten, Hidden64, Output32,
  GELU und Dropout0,1. Anschließend ein unidirektionales LSTM mit Hidden128.
  Die vorhandene Aggregation kombiniert letzten Zustand, Attention-Mittelwert,
  Maximum und Attention-Standardabweichung. Lineare Ausgabe auf 20 Klassen.
  Insgesamt **126.453 Parameter**.
- Klassen und Personenbezug: unverändert Classroom/M1, Klassen A–T;
  Aktivität einer räumlich zugeordneten Zielperson bei weiteren Personen im Raum.
  Kein gemeinsames Training über alle drei Empfänger.
- PCAP-Zeitstempel bleiben im Datensatz erhalten. Zeitdifferenzen werden
  mitgeladen, vom bestehenden klassischen LSTM jedoch ignoriert.

Die drei CSVs des CNN-Laufs `runs/Classroom_m1_242_seed42` werden direkt gelesen:
46.431 Trainings-, 11.531 Validierungs- und 19.749 Testfenster. Wie beim CNN
werden nur volle 64er-Batches verwendet (46.400/11.520/19.712).
Vor dem Training werden die SHA256-Hashes aller 40 Eingabedateien mit dem
CNN-Protokoll verglichen. Bei der Testauswertung werden zusätzlich dieselben
19.712 Zeilen und dieselbe Reihenfolge der Zielklassen geprüft.

Für diesen ersten Architekturaustausch gilt der CNN-Trainingsrahmen:
Seed42, Adam0,01, Batch64, maximal15 Epochen; bestes Modell nach Val-Loss,
EarlyStopping mit min_delta0,05/patience10. Die übliche Lernrate und längere
Laufdauer aus der GJWiFi-Konfiguration werden hier nicht übernommen.
PyTorch und TensorFlow verwenden unterschiedliche Initialisierungen und
Zufallsfolgen; es ist ein kontrollierter Modellvergleich mit gleichem Budget,
keine numerisch identische Reproduktion des ursprünglichen CNN-Trainings.
Ein einzelner Seed ist keine abschließende Leistungsbewertung des LSTM.

Fortschritt:

```bash
tail -f results/simwisense/runs/Classroom_m1_242_mlp_lstm_seed42/train.log
cat results/simwisense/runs/Classroom_m1_242_mlp_lstm_seed42/status.json
```

Nach Abschluss: `results.json`, `comparison.json`, `best_model.pt`,
`test_predictions.npz` und Confusion-Matrix-CSVs im Laufverzeichnis.
`comparison.json` vergleicht direkt mit der gespeicherten CNN-Referenz
(Test-Accuracy97,7577 %, Macro-F1 97,2493 %).

Prüfungen: Forward/Backward-Test mit Eingabe `(3,50,484)` und Ausgabe `(3,20)`
erfolgreich; endliche Gradienten geprüft. Datenachsen werden im Runner durch
arraygenauen Vergleich der getrennten Real-/Imaginärkanäle geprüft.
Die historischen Prozessmetadaten und das Startkommando stehen in `process.json`.
