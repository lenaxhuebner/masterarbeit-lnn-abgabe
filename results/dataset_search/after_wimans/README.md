# Datensatzsuche nach Abschluss von WiMANS

Stand: 19. Oktober 2026. Keine Trainingsläufe für neue Kandidaten gestartet.
**Aktualisierte Auswahlbedingung:** Transformer-/CNN-Ausgangsexperiment mit
eigener LSTM-Referenz ist inzwischen ausdrücklich akzeptiert. Der aktuelle
[modellunabhängige Vergleich](model_independent/README.md) bewertet 3DO,
DeepSeg und Widar3 neu; ältere Ausschlüsse allein wegen fehlender RNNs
sind überholt. WiFall bleibt Kandidat.

Voraussetzungen: echte HAR-Klassen, ursprüngliche CSI-Pakete mit Zeitbezug,
offizielles RNN samt reproduzierbarem Experiment und klarer Auswertung.
Ein vorhandener LSTM-Code allein ist kein Nachweis einer vollständigen
Reproduktionskette. Diese Recherche ersetzt die frühere Priorisierung von WiMANS.

**Weitere Suchrunde nach HomeHAR:** [Ergebnisse](round2/README.md).
Neu konkret geprüft: vollständiges WiFall-Rohdatenarchiv (928 CSVs,
232.941 Pakete), bislang ohne passende veröffentlichte RNN-Reproduktion.
Nexmon-HAR/Attention-GRU, RFBoost/RF-CRATE und neue Glasgow-Baselines
schließen die verbleibenden Anforderungen ebenfalls noch nicht vollständig.

## Zurückgestellt: CSI-Bench

- [Paper](https://arxiv.org/abs/2505.21866)
- [Offizielles Repository](https://github.com/guozhen-jenn-zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark)
- [Daten](https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench)
- Geprüfter Commit: `b1beac7b0fa46e01748901195ecfbe309dfc0180`.

Direkt aus den veröffentlichten HAR-Metadaten geladen: fünf Klassen
`jumping`, `running`, `seated-breathing`, `walking`, `wavinghand`.
Keine sechs Personenplätze mit Abwesenheitsnullvektoren. Training/Validierung/
Test und zusätzliche Domain-Splits werden als explizite IDs bereitgestellt.
Der offizielle LSTM ist ein zweilagiger BiLSTM mit 256 Zuständen je Richtung
und Dropout; Aktivitätsvorhersage per Klassenklassifikation.

Die aktuelle `RESULTS.md` nennt für HAR/LSTM 94,55 % Accuracy und F1=0,9454,
**nur Seed 42**, kein Drei-Seed-Mittelwert dieser LSTM-Zeile. Dies sind Angaben
der aktuellen Ergebnisdokumentation, keine von uns reproduzierten Zahlen.
Die Autoren haben Daten-Reshape-Probleme berichtigt und verwenden für ihre
aktuellen Resultate Kaggle Version 12. Alte Paper- und neue Repository-Zahlen
dürfen nicht stillschweigend vermischt werden.

Direkte Datenprobe:
`Multitask/sub_Human_h5/user_U01/act_jumping/env_E01/device_AmazonPlug/session_16000__freq56.h5`.
Enthält ausschließlich `CSI_amps`, Form `(56,500,1)`, float32, keine Attribute
und keinen Paketzeitvektor. SHA256 und genaue Struktur: `CSI-Bench/probe/h5_probe.json`.
Der offizielle Loader normalisiert und begrenzt/paddet auf 500 Zeitschritte
und 232 Merkmale. Er liefert keine Zeitabstände an das Modell.

Die aktuelle Datensatz-README kündigt passende Roh-MATs und einen Ordner
`RawContinuousRecording/` an. Die beiden getesteten korrespondierenden
MAT-Pfade (je Groß-/Kleinschreibung) lieferten 404. Das beweist nicht, dass
Rohdaten fehlen; Ablage und Namenszuordnung sind noch unbestätigt.
Originale Zeitstempel in einer tatsächlich heruntergeladenen Rohaufnahme
und der Abgleich Raw → H5 bleiben **offen**. Laut Paper werden stark
unregelmäßige oder gestörte Traces vor Benchmark-Aufnahme gefiltert.

`sample_metadata_preview.csv` ist ein auf 10 MB begrenzter Vorschau-Download.
Die letzte Zeile ist am Bytelimit abgeschnitten. Label-Mapping,
Train-/Test-ID-Dateien und Dataset-README wurden separat heruntergeladen.

Bewertung: zurückgestellt. Rohzeit-Anforderung nicht bestätigt;
Versionsunterschiede zwischen Paper, Daten und Ergebnisdateien verhindern
derzeit eine eindeutig zuzuordnende Reproduktionsreferenz.

## Neu geprüft, zurückgestellt: Zhuravchak / Retsediv CSI-HAR

- [Originalcode](https://github.com/Retsediv/WIFI_CSI_based_HAR)
- [Originaldaten](https://figshare.com/articles/dataset/14386892)
- Commit `747f8261a11fa87e368ed793acfc617b65a7b58e`.
- Drei Räume, sieben Aktivitätslabels, aber nur eine Versuchsperson.
  Figshare bietet ein 512.739.259 Byte großes ZIP; nur Metadaten geladen.

Der Routerdecoder liest zwar einen Zeitstempel aus dem ursprünglichen
Binärpaket. Der bereitgestellte CSV-Erfassungscode schreibt jedoch nur
Unterträgernummern, Amplituden und Phasen, ohne diesen Zeitstempel.
Die Rohzeit-Kette des veröffentlichten CSV-Datensatzes ist damit nicht
belegt. Außerdem setzt `model/train_lstm.py` in der geprüften Fassung
`val_dataset = train_dataset` und aktiviert ein Inception-Modell, während
LSTM-Aufrufe auskommentiert sind. Vorhandene Notebooks und alternative
Trainingswege wurden nicht vollständig ausgeführt. Somit derzeit keine
Empfehlung als sofort reproduzierbarer Paper-LSTM-Ersatz.

## Weitere Gegenprüfungen

- **ESP-Fi-HAR:** offizieller LSTM/GRU-Benchmark, klare sieben Klassen;
  wie im früheren Audit weiterhin fertige 950×52-Amplitudenexports,
  Rohpaket-Zeitkette nicht nachgewiesen.
- **WiAR:** Originalrepository bietet Roh-DAT-Dateien und Intel-CSI-Decoder;
  im geprüften Originalbestand kein vollständiges RNN-Trainingsrezept
  für eine direkt zu reproduzierende LSTM-Referenz gefunden.
- **OPERAnet:** Primärpaper dokumentiert Paketzeitstempel in Millisekunden,
  sechs Teilnehmer und sechs tägliche Aktivitäten; ursprüngliche
  Validierungsbaseline ist CNN. Ein passendes offizielles RNN-Experiment
  wurde in dieser Suche nicht bestätigt.
- **FuseFi:** zeitbewusste Attention/GRU-Implementierung bleibt interessant,
  aber die vorgeschaltete MATLAB-Sanitization und der Datenzugang bleiben
  außerhalb der verifizierten Reproduktionskette.

## Neue Gegenprüfung: HomeHAR / OfficeHAR, Wi6CSI und WiSense

Details mit Rohdatenproben: [HomeHAR / OfficeHAR](OfficeHAR/AUDIT.md).
HomeHAR wurde inzwischen vollständig auf Rohdatenebene geprüft: alle 28 CSVs,
2,53 GB, SHA256 bestätigt. 5,42 Mio. lesbare CSI-Zeilen, 6.065 beschädigte
Zeilen; acht Dateien mit Zeitfehlern. Der Zeitzuordnungsfehler des offiziellen
Parsers wurde praktisch nachgewiesen. Fehlender Trainingspfad und anschließende
Klassenbalancierung verändern den möglichen Trainingsumfang erheblich.
CNN-BiLSTM-Vorwärtsdurchlauf erfolgreich, aber keine Ergebnisreproduktion.
Damit **kein vorbehaltlos geeigneter Hauptbenchmark für exakte Reproduktion**;
für eigene bereinigte Zeitexperimente grundsätzlich interessant.

**Wi6CSI:** offizieller Commit `efe24b8fd3c1dfaa6d20900086f011e6519291b4`.
`end_to_end_pipeline.m` legt T4 als Test fest, verarbeitet Amplitude/Phase
mit Filtern, Subcarrier-Auswahl und CWT bei angenommenen 800 Hz. Ein echter
Paketzeitvektor wird in diesem Skript nicht verwendet; `time_axis` wird
synthetisch erzeugt. Im Notebook werden Fenster mit 75 % Überlappung erzeugt,
anschließend Trainingsfenster zufällig in Train/Val geteilt. Der CNN-Ausgang
hat Achsen Frequenz×Zeit×Kanäle; `Reshape((-1, x.shape[-2]*x.shape[-1]))`
macht die verbleibende Frequenzachse zur LSTM-Sequenz. Daher im geprüften
Modell kein einfacher Austausch eines RNN über ursprüngliche Paketzeiten.
Rohdaten laut Repository 1,5 TB; kein großer Download gestartet.

**WiSense:** Commit `eae8eaac350f68c4a056bbdcde6ce211324bec4a`.
`code/LSTM.m` lädt Excel-Zeilen, teilt mit ungesetztem RNG 6000/3620 Zeilen
und übergibt je Beispiel eine Matrix 90×1 an `sequenceInputLayer(90)`.
Das entspricht 90 Merkmalen und nur einem Zeitschritt, keiner zeitlichen
CSI-Sequenz. Damit keine geeignete Referenz für unseren Zeitmodellvergleich.

Ergebnis: Noch kein vollständig verifizierter Ersatz. HomeHAR / OfficeHAR
bieten einen neuen, konkret belegten Rohdatenansatz, aber mit unten
dokumentierten Einschränkungen. Keine Trainingsläufe gestartet.
