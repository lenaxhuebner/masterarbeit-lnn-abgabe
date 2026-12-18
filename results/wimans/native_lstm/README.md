# WiMANS: vollständiger LSTM-Lauf ohne Pooling

Nach dem erfolgreichen Drei-Epochen-Pilot: zehn unabhängige Läufe mit
Seeds 39–48, je 200 Epochen. Der Pilot bleibt separat gespeichert.
Modell: `src/models/wimans_native_lstm.py`. Aufruf:

```bash
.venv/bin/python -u scripts/run_wimans_native_lstm.py
```

Eingabe sind alle ursprünglichen Amplitudenpakete jeder Aufnahme, ohne
Mittelung oder Interpolation. Die exakte Übereinstimmung aller 1.881 NPYs
mit `abs(raw CSI).astype(float32)` wurde im Pilot für jede Rohaufnahme
geprüft. Originalzeitstempel sind gespeichert, werden vom gewöhnlichen
LSTM aber nicht als zusätzliche Eingabe verwendet.

Gleiche Konfiguration wie im Pilot: BatchNorm auf gültigen Paketen,
PackedSequence-LSTM(270,512), Linear(512,54), Batchgröße 16, Adam 0,001,
gewichtete BCE mit pos_weight=6 und Schwelle 0,5. Gleicher 1.504/377-Split
wie in der Originalreproduktion, keine Maskierung echter Pakete. Technisches
Batch-Padding wird vor BatchNorm und LSTM entfernt.

Wie bisher Auswahl anhand der besten Test-Accuracy über die Epochen;
es gibt noch kein unabhängiges Validierungsset. Gegenüber dem gepoolten
Paper-Benchmark ändern sich neben Pooling auch Batchgröße und Umgang
mit Padding. Ein Genauigkeitsunterschied ist daher nicht allein dem
Pooling zuzuordnen.

Fortschritt:

```bash
tail -f results/wimans/native_lstm/train.log
cat results/wimans/native_lstm/status.json
# Details zur jeweiligen Epoche, z.B. im ersten Lauf:
cat results/wimans/native_lstm/seed_39/status.json
```

`seed_*/` enthält je Lauf Metadaten, Split, Geschichte und beste Gewichte.
`completed_runs.json` wird nach jedem fertigen Seed aktualisiert.
`result.json` und `comparison.json` entstehen nach zehn abgeschlossenen
Seeds. Abgeschlossene Seeds können bei erneutem Start übersprungen werden;
ein unterbrochener Seed beginnt wieder von vorn. Beste Gewichte enthalten
keinen Optimizerzustand für eine Fortsetzung mitten im Lauf.

Basierend auf dem Pilot mit etwa 16 Sekunden pro Epoche ergibt sich grob
eine Laufzeit von neun Stunden für 2.000 Epochen. Die tatsächliche Dauer
hängt von GPU-Auslastung, Speicher- und Dateizugriffen ab.
