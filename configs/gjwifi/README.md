# GJWiFi

Die 30 ZIP-Archive bleiben komprimiert. Die Vorverarbeitung liest jede CSV
direkt aus dem jeweiligen Archiv und speichert pro Person zwei zufällig lesbare
NumPy-Shards: 90 logarithmierte Amplitudenmerkmale (3 Empfangsantennen mal 30
Subcarrier) und die originalen Paketzeitpunkte. Es findet keine zeitliche
Interpolation statt.

Standardmäßig werden vollständige 2-s-Fenster im Abstand von 1 s erzeugt.
Fenster überschreiten niemals die Grenze einer Aufnahme. In jedem LOSO-Fold
bildet eine vollständige Person den Testsplit. Von den übrigen Personen werden
pro Aktivität 20 Prozent vollständige Aufnahmen für die Validierung gewählt.
Überlappende Fenster derselben Aufnahme bleiben dadurch immer im selben Split.

```bash
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.preprocessing
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.windowing
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.splitting
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.normalization \
  data/manifests/gjwifi/loso_recording_validation_80_20/fold_test_subject_01.csv
```

`GJWiFiDataset` kann Paketverluste reproduzierbar zur Laufzeit simulieren. Die
Parameter `packet_loss_rate`, `packet_loss_seed` und `packet_loss_model` (`iid`
oder `burst`) bestimmen die Bedingung. Die entfernten Pakete werden nicht
interpoliert; die Zeitdifferenzen der verbleibenden Pakete enthalten daher die
entstandenen Lücken.

## Paper-naher Sechs-Klassen-Vergleich

Die Variante für Elkelany et al. (AICS 2024) bleibt von der bisherigen
12-Klassen-Pipeline getrennt. Sie fasst die zwölf Aktivitätsabschnitte zu sechs
semantischen Klassen zusammen, filtert Amplitudenausreißer mit einem
Hampel-Filter, erzeugt 1-s-Fenster mit 10 Prozent Überlappung und erstellt pro
Umgebung zehn LOSO-Folds. Die Min-Max-Parameter werden für jeden Fold nur aus
dem Trainingssplit bestimmt.

```bash
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.paper_preprocessing
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.windowing \
  --recordings data/manifests/gjwifi/paper_6class/recordings.csv \
  --processed-root data/processed/gjwifi/paper_amplitude_hampel \
  --output data/manifests/gjwifi/paper_6class/windows_1s_overlap10.csv \
  --window-seconds 1 --stride-seconds 0.9
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.paper_splitting
PYTHONPATH=. .venv/bin/python -m src.data.gjwifi.paper_normalization
```

Für den eigentlichen Modellvergleich wird dieselbe paper-nahe Vorverarbeitung
für ein MLP-LSTM und ein MLP-CfC verwendet. Beide Modelle besitzen denselben
MLP-Encoder, dieselbe Hidden Size und dieselbe Sequenzaggregation. So bleibt
die zeitliche Modellklasse der wesentliche Unterschied. Für einen kurzen
Seed-1-Pilotlauf werden zunächst nur das MLP-LSTM und drei E1-Personen mit
unterschiedlicher bisheriger Schwierigkeit verwendet: Person 4 (schwierig),
Person 10 (mittel) und Person 3 (leicht):

```bash
bash scripts/run_gjwifi_e1_lstm_pilot.sh
```

Der vollständige Vergleich über alle zehn Personen kann mit
`scripts/run_gjwifi_e1_model_comparison.sh` ausgeführt werden. Der Pilotlauf
ersetzt keine Auswertung über alle Personen.
