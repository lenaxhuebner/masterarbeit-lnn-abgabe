# WiMANS: Aktivitätserkennung mit genau einer Person

594 Aufnahmen aus Classroom/5 GHz, jeweils genau eine Person, neun
Aktivitäten mit je 66 Aufnahmen einschließlich `nothing` (Ruhe bei
Anwesenheit). Die Identität wird für das Ziel ignoriert, Abwesenheit ist
keine Klasse. Ganze Aufnahmen bleiben zusammen.

Wie im bisherigen Originalprotokoll: zufälliger 80/20-Split,
`train_test_split(test_size=.2, shuffle=True, random_state=39)`, ohne
Stratifizierung und ohne Trennung nach Personen. Damit entstehen 475
Trainings- und 119 Testaufnahmen. Kein Validierungsset. Derselbe Split für
alle drei Trainingsseeds 39–41; je 200 Epochen. Beste Gewichte anhand der
höchsten Test-Accuracy, keine unabhängige Testauswertung.

Unser bisheriges natives LSTM: BatchNorm nur gültiger Pakete,
PackedSequence-LSTM(270,512), letzter Zustand, Linear(512,9). Keine
zeitliche Mittelung, Interpolation oder explizite Zeitangabe als Modelleingabe.
Amplituden sind für alle ausgewählten Aufnahmen gegen rohe CSI-Pakete
verifiziert; SHA256 wird vor Start erneut kontrolliert. Batchgröße 16,
Adam 0,001 ohne Weight Decay.

Da pro Fenster genau eine Aktivität vorhergesagt wird: Cross-Entropy statt
54-dimensionaler Multi-Label-BCE; Auswahl per Argmax (entspricht Softmax-
Top-1). Damit unterscheidet sich der neue Versuch vom Paper zusätzlich in
Aufgabe, Teilmenge und Ausgabeschicht. Die Accuracy kann nicht direkt als
Verbesserung gegenüber der bisherigen Multi-User-Accuracy interpretiert werden.

```bash
data/processed/wimans/env/bin/python -u scripts/run_wimans_single_person_lstm.py
tail -f results/wimans/single_person_lstm/train.log
cat results/wimans/single_person_lstm/status.json
```

`split.json` enthält IDs und Klassenverteilung, `samples.json` das einzige
Aktivitätsziel und die ursprüngliche Personen-ID je Aufnahme. Pro Seed:
`history.json`, `best_model.pt`, `best_predictions.npz`, `confusion_counts.csv`,
`classification_report.json`, `result.json`. Nach jedem Seed außerdem
`partial_result.json`; abschließend `result.json` mit Mittelwert und
Populationsstandardabweichung über drei Seeds.

Der ursprünglich mit zehn Seeds gestartete Versuch wurde nach Seed 41
geordnet beendet. `plan.json` dokumentiert die Begrenzung auf drei Seeds;
`status.json` bestätigt deren vollständigen Abschluss. Die ursprünglichen
Prozesslogs verwenden noch den Zähler `/10`; die Ergebniszusammenfassung
bezieht sich auf die drei tatsächlich ausgeführten Seeds 39, 40 und 41.
Neue Starts verwenden standardmäßig `--seeds 39 40 41`.

Ein gesetztes `STOP_AFTER_SEED` verhindert den nächsten Seed. Vorherige
vollständige Seeds werden beim erneuten Start übersprungen. Ein
unterbrochener Seed beginnt neu; kein Mid-Epoch-Resume. Bestehende Ergebnisse
des ursprünglichen Multi-User-Versuchs und des Piloten bleiben erhalten.
