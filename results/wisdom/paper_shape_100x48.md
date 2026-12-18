# WISDOM: Versuch mit 100 × 48 Eingaben

Dieser Versuch untersucht die in der Paperbeschreibung angegebene Eingabeform.
Lauf: [har_rnn_70_35_paper100x48_seed1](runs/har_rnn_70_35_paper100x48_seed1).
Dieser Versuch bleibt getrennt vom abgeschlossenen Originalcode-Lauf 50 × 50.

## Abgeschlossenes Ergebnis (Seed1)

| Kennzahl | Originalcode 50 × 50 | Variante 100 × 48 |
|---|---:|---:|
| Test-Accuracy | 94,0013 % | **95,1187 %** |
| Test-Macro-F1 | 93,9335 % | **95,2392 %** |
| Test-Loss | 0,19815 | 0,15311 |
| Testfenster | 1.517 | 758 |
| Ausgeführte Epochen | 38 | 79 |
| Wiederhergestellte Epoche | 28 | 69 |
| Training inklusive Endauswertung | 152,88 s | 248,17 s |

Die neue Accuracy liegt um **1,1174 Prozentpunkte** höher. Dies ist ein
deskriptiver Vergleich zweier einzelner Läufe mit unterschiedlichen
Testfenstern. Fensterlänge und Unterträgerauswahl wurden gemeinsam verändert;
ein isolierter oder statistisch abgesicherter Vorteil ist nicht nachgewiesen.

Der neue Wert liegt in der Größenordnung der im Paper textlich genannten
ungefähr95% für größere unkomprimierte LSTMs. Aufgrund der hier dokumentierten
Rekonstruktionsannahmen ist weiterhin keine identische Paper-Reproduktion belegt.

Die 758 gespeicherten Testvorhersagen wurden unabhängig in Accuracy, Macro-F1
und Konfusionsmatrix umgerechnet. Alle Werte stimmen mit `metrics.json` überein.
Die gespeicherten Modellgewichte stimmen exakt mit dem vom EarlyStopping-
Callback gespeicherten Bestzustand aus Epoche69 überein.

- [Kennzahlen](runs/har_rnn_70_35_paper100x48_seed1/metrics.json)
- [Klassenmetriken](runs/har_rnn_70_35_paper100x48_seed1/test_per_class_metrics.csv)
- [Konfusionsmatrix](runs/har_rnn_70_35_paper100x48_seed1/test_confusion_counts.csv)
- [Prüfprotokoll](runs/har_rnn_70_35_paper100x48_seed1/verification.json)

## Festgelegtes Protokoll

- Dieselben 18 Rohdateien, ihre Reihenfolge und gültigen IQ-Pakete wie im
  50 × 50-Versuch. Die Rohdatei-Prüfsummen wurden vor der Aufbereitung geprüft.
- Originalparser, Abschneiden der ersten/letzten 1.500 gültigen Pakete,
  Amplitudenbildung, float32-Konvertierung, 99.-Perzentil-Clipping vor dem Split
  und zufälliges 81/9/10-Splitverfahren wie im Originalcode.
- Änderung: nichtüberlappende Fenster mit **100 Paketen** und **48
  Datenunterträgern**. Keine Zeitinterpolation; Originalzeiten bleiben als
  parallele Provenienz erhalten und sind kein Modellinput.
- 7.578 Fenster insgesamt: 6.138 Training, 682 Validierung, 758 Test.
- Originale Modellfunktion: BatchNorm → LSTM(70, return_sequences=True) →
  LSTM(35) → Dense(6, softmax). Durch die kleinere Merkmalszahl nun 48.568
  Parameter insgesamt statt 49.136 im 50 × 50-Modell.
- Adam mit lr0.001 und übrigen Keras-Defaults, Batch8, maximal 100 Epochen.
  Original-EarlyStopping: Val-Loss, min_delta0.0001, Patience10,
  start_from_epoch5, beste Gewichte bei Early Stopping wiederherstellen.
- Initialisierungsseed1, Split-random_state1; dieselbe unveränderte
  TensorFlow2.15.1/Keras2.15.0-Umgebung und RTX3070Ti wie zuvor.
- Testauswertung nach Abschluss, keine Test-basierte Modellauswahl.

## Ableitung der 48 Unterträger

Die genaue Indexliste der Autoren ist nicht veröffentlicht. Die vorliegenden
64 komplexen Logwerte haben nahezu durchgehend Nullwerte an den Indizes
0–5, 32 und 59–63 (mindestens 99,9887 % Nullanteil je Guard-/DC-Index
über alle 18 Einzeldateien). Das stützt die Interpretation als zentrierte
64-Bin-Folge mit DC bei32 und 52 belegten Positionen6–31 und33–58.

Für diesen Versuch werden diese52 Positionen genommen und die vier üblichen
Legacy-20-MHz-Piloten bei den Frequenzindizes −21, −7, +7 und +21 entfernt.
In der angenommenen zentrierten Ablage sind das die nullbasierten
komplexen Logindizes **11, 25, 39 und 53**. Übrig bleiben48 Datenpositionen.
Es wird kein zusätzlicher FFT-Shift angewendet.

Die aktive Legacy-Unterträgermenge und die Pilotfrequenzen sind in der
[Espressif-Dokumentation](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/wifi-driver/wifi-vendor-features.html)
beschrieben. Die dort auch beschriebene native CSI-Reihenfolge darf nicht
ungeprüft auf diese bereits geloggte64-Werte-Folge übertragen werden; die
zentrierte Interpretation wird hier aus deren beobachtetem Nullmuster
abgeleitet. Dies bleibt eine dokumentierte Rekonstruktionsannahme für den
Versuch, keine Behauptung der exakten Autorenkonfiguration.

Die vollständige Indexliste und die Nullanteile/Mittelamplituden je Bin und
Rohdatei stehen unter `carrier_selection` im Präparationsmanifest:
`data/processed/wisdom/paper_shape_100x48/manifest.json`.

## Prüfungen und Grenzen

Alle 18 Dateien besitzen dieselben akzeptierten Paketanzahlen wie im ersten
Lauf. Die48 ausgewählten Frequenzpositionen wurden gegen die Menge
−26…−1,+1…+26 ohne die vier Piloten geprüft. Das erste vorbereitete Fenster
jeder Datei stimmt exakt mit dem Ausschnitt der geänderten Transformation
überein. Shapes, Klassenlabels, endliche Eingabewerte, Split-IDs und die
100 zugehörigen Zeitwerte je Fenster sind geprüft; die Array-Prüfsummen
werden vor dem Training erneut kontrolliert.

100er- und50er-Fenster erzeugen unterschiedliche Beispiele. Derselbe
Splitalgorithmus liefert deshalb **andere Testfenster**. Ein späterer
Unterschied der Accuracy isoliert weder den Effekt der Fensterlänge noch
den Effekt der Unterträgerauswahl. Die Aufnahmen sind wie im Original
zwischen den Teilmengen geteilt; kein LOSO-Test.

Die Paperdimension wird damit erreicht. Übrige nicht eindeutig zugeordnete
Paperdetails (genaue Unterträgerliste, Testbeispiele, Personen-/Wiederholungs-
zuordnung und Initialisierungsseeds) bleiben offen.

## Dateien und Wiederholung

Präparation:

```bash
CUDA_VISIBLE_DEVICES=-1 results/deepseg/setup/venv/bin/python \
  scripts/run_wisdom_original.py prepare --variant paper_100x48
```

Der bereits vorbereitete Bestand wird nicht überschrieben. Trainingskommando
und Prozess-ID stehen im Lauf unter `launch.json`; NVIDIA-Bibliothekspfade
müssen wie beim ersten Lauf aus der vorhandenen Umgebung gesetzt sein.
`config.json`, `history.csv` und `status.json` dokumentieren den Verlauf.
Die Kennzahlen stehen in `metrics.json` und das Modell unter
`har_rnn_70_35/`. Code-Snapshot und Paketversionen liegen im Laufverzeichnis.
