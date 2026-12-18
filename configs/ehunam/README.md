# EHUNAM-Konfigurationen

Versionierte Konfigurationen fuer EHUNAM-Experimente. Fuer alle neuen Laeufe
wird genau ein Splitprotokoll verwendet:

- Eine Person ist vollstaendig Testperson.
- Rund 80 Prozent der Aufnahmegruppen aller anderen Personen bilden Training.
- Rund 20 Prozent bilden die Validierung fuer Early Stopping.
- Alle Receiver und Fenster derselben physischen Aufnahme bleiben zusammen.

Die sieben Fold-Manifeste und ihre train-only Normalisierungen werden erzeugt
mit:

```bash
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.loso
PYTHONPATH=. .venv/bin/python -m src.data.ehunam.normalization --loso
```

## Schneller Versuch mit einer Testperson

Am Anfang der Modellentwicklung wird nur ein Fold ausgefuehrt. Person `f`
ist dabei die Testperson; die 80/20-Aufteilung der anderen Personen steuert
Training und Early Stopping:

```bash
PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run loso \
  --test-subject f \
  --settings configs/ehunam/pilot_mlp_lstm_hidden39_layers2_settings.json \
  --results-dir results/ehunam/runs/subject_holdout_f/mlp_lstm_hidden39_layers2
```

## Vollstaendiges LOSO

Wird `--test-subject` weggelassen, fuehrt derselbe Runner alle sieben Folds
aus. Jede Person ist dann genau einmal Testperson:

```bash
PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.run loso \
  --settings configs/ehunam/pilot_mlp_lstm_hidden39_layers2_settings.json \
  --results-dir results/ehunam/runs/loso/mlp_lstm_hidden39_layers2
```

Der beste Checkpoint jedes Folds wird anhand des Validierungsverlusts
ausgewaehlt und danach auf der zurueckgehaltenen Person ausgewertet. Die
Zusammenfassung enthaelt Testmetriken pro Person sowie Mittelwert,
Standardabweichung und Median. Der `loso`-Befehl aktiviert die Testauswertung
unabhaengig von `evaluate_test` in der JSON-Konfiguration.

Fuer eine explorative Vorauswahl koennen mehrere `--test-subject`-Optionen
wiederholt werden, z.B. `--test-subject a --test-subject d --test-subject f`.
Die MLP-Encoderparameter `encoder_hidden_size`, `encoder_output_size`,
`encoder_dropout` und `encoder_activation` werden in der Konfiguration gesetzt;
fuer die Aktivierung sind `relu`, `tanh`, `gelu` und `silu` verfuegbar.

Beim CNN-Encoder steuert `encoder_cnn_channels` gleichzeitig Breite und Tiefe:
`[16]` erzeugt eine Conv1d-Schicht, `[8, 16]` zwei Schichten. Die Kernelgroesse
und die Zahl der nach dem adaptiven Pooling erhaltenen Frequenzpositionen werden
mit `encoder_cnn_kernel_size` beziehungsweise
`encoder_cnn_pooled_subcarriers` gesetzt. Ohne diese Angaben bleiben die
bisherigen Standardwerte `[8, 16]`, `5` und `8` aktiv.

Eine optionale kausale Residualfaltung zwischen Frame-Encoder und Zeitmodell
wird mit `temporal_conv_enabled: true` eingeschaltet. Zwei Conv1d-Schichten
erkennen dann lokale Muster entlang aufeinanderfolgender Messungen. Die
Kernelgroesse und der Dropout werden mit `temporal_conv_kernel_size` und
`temporal_conv_dropout` gesetzt. Stride 1 und linksseitiges Padding erhalten
die Zahl, Reihenfolge und Zeitstempel aller Messpunkte. Ohne die Option bleibt
die bisherige Architektur unveraendert.

## Adaptive CNN-Suche

Die lange CNN-Suche wird durch `cnn_search_17h_settings.json` beschrieben und
mit folgendem Befehl ausgefuehrt:

```bash
PYTHONPATH=. .venv/bin/python -u -m src.experiments.ehunam.cnn_search \
  --settings configs/ehunam/cnn_search_17h_settings.json
```

Der Runner testet Tiefe und Kanalzahl zunaechst mit Seed 1, reicht den Gewinner
an die Kernel- und Poolingstufe weiter und bestaetigt danach die zwei besten
Gesamtkonfigurationen mit Seeds 2 und 3. Bereits abgeschlossene Kandidaten mit
vorhandener `loso_summary.json` werden bei einem Neustart wiederverwendet.
