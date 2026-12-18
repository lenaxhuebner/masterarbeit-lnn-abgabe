# WiMANS: LSTM-Pilot auf ursprünglichen Paketfolgen

Ziel: Speicherbedarf, Trainingsstabilität und Laufzeit eines LSTM ohne
zeitliches Pooling prüfen. Der Pilot umfasst **drei Epochen mit Seed 39**
auf dem vollständigen bisherigen Split: 1.504 Trainings-/377 Testaufnahmen,
Classroom, 5 GHz, Activity. Das ist noch kein Vergleich konvergierter Modelle.

## Rohdaten und Herkunft

`scripts/prepare_wimans_native.py` lädt alle zugehörigen Roh-MAT-Dateien
vorübergehend nach `/tmp/wimans-native-raw/`. Wegen nur etwa 1,5 GB freiem
Festplattenspeicher ist dies keine dauerhafte Rohdatenablage. Der Cache
kann bei einem Neustart verloren gehen; dann kann er erneut heruntergeladen werden.

Für jede Aufnahme wird die vollständige komplexe CSI-Paketfolge gelesen.
`abs(csi).astype(float32)` wird **für alle Pakete exakt** gegen den
vorhandenen offiziellen NPY-Export verglichen. Bei Abweichungen wird
abgebrochen. Erst nach erfolgreicher Prüfung aller 1.881 Dateien startet
das eigentliche Pilottraining. Es liest zur Effizienz die dann nachweislich
numerisch identischen Amplitudenexports. Es wird nicht auf komplexen
Real-/Imaginärkanälen trainiert, sondern auf 270 Amplituden pro Rohpaket.

Originale `timestamp_low`-Werte, relative Zeit in Sekunden und Paketabstände
bleiben dauerhaft unter `data/processed/wimans/native_times/` erhalten.
Die Auswertung berücksichtigt uint32-Überläufe und meldet rückläufige
Zeitstempel als Fehler. Der erste Zeitabstand ist definitionsgemäß null.
SHA256, Paketanzahl und Dauer stehen in `raw_manifest.json`; einzelne
Prüfprotokolle werden bereits während des Downloads gespeichert.

## Architektur und Änderungen

`src/models/wimans_native_lstm.py`:

**BatchNorm(270) → LSTM(270,512) → letzter Zustand → Linear(512,54)**

- Keine Mittelung, Interpolation, Unterabtastung oder Fensterzerlegung.
- Variable Paketanzahl; Padding nur zum Zusammenstellen eines Batches.
  PackedSequence entfernt es vor BatchNorm und LSTM. Damit beziehen sich
  auch die Normalisierungsstatistiken ausschließlich auf echte Pakete.
- Batchgröße **16 statt 128**, da die Sequenzen ohne Pooling ungefähr
  zehnmal länger sind. Testauswertung ebenfalls in kleinen Batches.
- Originaler Split, Aktivitätskodierung, Adam 0,001, pos_weight=6,
  Sigmoid-Schwelle 0,5 und personenweise Exact-Match-Accuracy bleiben erhalten.
- Standard-LSTM erhält Paketfolge und Amplituden, keine expliziten Δt.
  Zeitstempel stehen für spätere CfC- und Ausfallversuche bereit.
- Keine torch.compile-Kompilierung; zunächst normale cuDNN-Ausführung.
- Auswahl nach bester Test-Accuracy wie im Referenzprotokoll. Es gibt noch
  kein unabhängiges Validierungsset.

Wegen geänderter Batchgröße, Padding-Verarbeitung und kurzer Trainingsdauer
ist ein direkter Accuracy-Vergleich mit dem 200-Epochen-Paperresultat nicht
aussagekräftig. Der Pilot soll die Voraussetzungen für einen späteren
LSTM/CfC-Vergleich auf identischen nativen Eingaben schaffen.

## Start und Fortschritt

```bash
.venv/bin/python -u scripts/prepare_wimans_native.py
data/processed/wimans/env/bin/python -u scripts/run_wimans_native_lstm_pilot.py --wait-for-raw

tail -f results/wimans/native_lstm_pilot/raw_download.log
tail -f results/wimans/native_lstm_pilot/train.log
cat results/wimans/native_lstm_pilot/status.json
```

`raw_progress.json`: geprüfte Rohaufnahmen. `history.json`: Epochenmetriken.
`result.json`: endgültiges Pilotergebnis. `best_model.pt`: beste Pilotgewichte.
`smoke.json`: ausschließlich synthetischer GPU-Test, keine Dataset-Accuracy.

Der vorherige CfC-Lauf wurde nach zwei vollständigen Wiederholungen beendet;
deren Gewichte und Protokolle bleiben in `../cfc_comparison/` erhalten.
