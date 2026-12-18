# WiMANS: Originales LSTM-Experiment

Konfiguration: Classroom, 5 GHz, Activity, 0–5 Personen, zehn Wiederholungen
mit Seeds 39–48 und je 200 Epochen. Referenz: **60,6 ± 0,28 %** in
[Tabelle 2 des Papers](https://arxiv.org/html/2402.09430v2).
Die Reproduktion gilt erst nach Auswertung der zehn tatsächlichen Läufe als
abgeschlossen. `smoke.json` enthält ausschließlich einen synthetischen
GPU-Funktionstest und keine Erkennungsleistung.

## Daten und unveränderter Originalcode

- [Offizieller Code](https://github.com/huangshk/WiMANS), Commit
  `c36f94f20a5834fed22c6c208bb893ae4ae3f4e4`, lokal unter
  `data/raw/wimans/upstream/`. Downloadarchiv:
  `https://codeload.github.com/huangshk/WiMANS/tar.gz/c36f94f20a5834fed22c6c208bb893ae4ae3f4e4`.
- [Offizieller Datensatz](https://www.kaggle.com/datasets/shuokanghuang/wimans).
  Es werden alle 1.881 Amplitudendateien der ausgewählten Bedingung heruntergeladen.
  `dataset_manifest.json` dokumentiert Reihenfolge, Formen und SHA256-Prüfsummen.
  Die Arrays werden geprüft, fehlende Aufnahmen führen zum Abbruch.
- Die Trainingsdaten sind die **veröffentlichten Amplitudenexports**, keine
  vollständige lokale Kopie aller komplexen Roh-MAT-Dateien. Drei zuvor
  geprüfte originale Rohaufnahmen bleiben unter `data/raw/wimans/raw_probes/`
  erhalten; deren Paketzeitstempel und exakte Übereinstimmung mit dem
  Amplitudenexport sind unter `results/dataset_search/wimans_*probe*.json`
  dokumentiert. Der vollständige Rohdaten-Download gehört noch nicht zu
  diesem Referenzlauf. Der Original-LSTM nutzt keine Paketzeitstempel.

Der Wrapper ruft den offiziellen Einstieg `run.run()` mit
`--model=LSTM --task=activity --repeat=10` auf. Nur die Pfade und die
Auswahl des 5-GHz-Bands werden im Speicher gesetzt; zusätzliche Beobachter
schreiben Fortschritt und die vom Originaltrainer zurückgegebenen Gewichte.
Originaldateien werden nicht editiert.

Beibehalten werden das vordere Nullpadding auf 3.000 Pakete, Pooling über
zehn Punkte, LSTM mit 512 Zuständen, Adam mit Lernrate 0,001, Batchgröße 128,
gewichtete BCE und Schwelle 0,5. Der originale 80/20-Split mit
`random_state=39` umfasst 1.504 Trainings- und 377 Testaufnahmen.
`split.json` hält die konkreten Dateinamen fest.

**Methodische Einschränkung:** Wie im Original wird nach jeder Epoche auf
dem Testset ausgewertet und das Modell anhand der besten Test-Accuracy
ausgewählt. Das ist keine unabhängige Testauswertung. Die Accuracy wird
über sechs Personenpositionen pro Aufnahme bestimmt; auch abwesende
Personen mit Nullvektor zählen mit. Sie entspricht nicht der gewöhnlichen
Accuracy einer einzelnen Aktivitätsklasse pro Aufnahme.

## Software und Start

Separate Umgebung: `data/processed/wimans/env/`. Die Projektumgebung
`.venv` dient nur dem Download und der Ablaufsteuerung.

Veröffentlichte Kernversionen: Python 3.9.12, PyTorch 2.0.1, CUDA 11.7,
cuDNN 8.5, NumPy 1.21.5, Pandas 1.4.2, SciPy 1.7.3,
Scikit-learn 1.0.2 und ptflops 0.7. PyTorch stammt aus dem offiziellen
pip-CUDA-Wheel statt dem Anaconda-Build. Die vollständige Anaconda-Umgebung
mit vielen ungenutzten Programmen wurde nicht geklont; transitive Pakete
und einige Buildvarianten weichen ab. Daher wird keine bitgenaue
Übereinstimmung mit dem Paper zugesichert. `metadata.json`,
`pip_freeze.txt` und `conda_explicit.txt` halten die lokale Umgebung fest.

```bash
# End-to-End: vorhandene Downloads prüfen/ergänzen, danach vollständiges Training
.venv/bin/python -u scripts/run_wimans_reproduction_queue.py

# Nur Training, sobald dataset_manifest.json vorliegt
data/processed/wimans/env/bin/python -u scripts/run_wimans_reproduction.py

# Fortschritt
cat results/wimans/reproduction/pipeline_status.json
tail -f results/wimans/reproduction/download.log
tail -f results/wimans/reproduction/train.log
```

`pipeline.pid` bezeichnet den gestarteten Hintergrundprozess. Bei laufendem
Training enthält `status.json` zusätzlich Wiederholung und Epoche (jeweils
nullbasiert). Eine zweite Queue wird durch eine Dateisperre verhindert.
Downloads können fortgesetzt werden. Training kann nach einem Abbruch nicht
mitten in einer Epoche fortgesetzt werden; der originale Ablauf beginnt
erneut bei Seed 39. Ein vorhandenes abschließendes `result.json` wird nicht
überschrieben. Vor einem absichtlichen neuen Versuch ist der Ergebnisordner
zu archivieren.

## Ergebnisse

- `train.log` und `epochs.log`: vollständiger Trainingsverlauf.
- `best_repeat_0.pt` bis `best_repeat_9.pt`: beste Gewichte pro Wiederholung,
  mit dem `_orig_mod.`-Präfix des originalen `torch.compile`-Modells.
- `result.json`: ursprüngliches Ergebnisformat, entsteht nach allen zehn Läufen.
- `comparison.json`: beobachteter Mittelwert, Standardabweichung und Abstand
  zur Paperreferenz, entsteht erst nach erfolgreichem Abschluss.

Der spätere Austausch durch CfC/LNN und die Simulation unregelmäßiger
Paketankünfte sind getrennte Folgeexperimente.
