# WISDOM: Zuordnung von Paper, Code, Daten und Modellen

**Aktualisierte Nutzerwahl:** Die Referenz ist nun das unkomprimierte
`har_rnn_70_35` (LSTM 70 → 35, rechnerisch 49.136 Parameter insgesamt).
Es ersetzt `har_rnn_34` wegen der ebenfalls zweischichtigen EHUNAM-Architektur.
`reference_protocol.json` und `results/wisdom/README.md` sind aktualisiert.
Die nachstehende ursprüngliche Zuordnung und die Metadatenproben bleiben
als Prüfgeschichte erhalten. Für `har_rnn_70_35` liegen gelistete Modelle
in den drei öffentlichen Läufen vor, aber keine verifizierte Zuordnung einer
konkreten Accuracy zum exakten Artefakt. Das Journalpaper Abschnitt 3.3/Fig. 5
berichtet ungefähr 95 % für größere unkomprimierte LSTMs; das ist keine
eindeutige Ergebniszeile für dieses 50 × 50-Codeartefakt.

Stand: 21. Oktober 2026. Aufgabe: veröffentlichte LSTM-Referenz dem tatsächlich
zugänglichen Material zuordnen. Keine Trainingsläufe gestartet. Rohdaten nicht
vollständig heruntergeladen; für die Datensatzzuordnung wurden die öffentlichen
Verzeichnislisten geprüft. Die frühere Paketzeitprobe bleibt eine Präfixprobe.

## Ergebnis und gewählte Referenz

Die **öffentliche Code-/Artefaktreferenz** ist konkret zuordenbar:
Commit `577ca900e4048d7a0b914d763049841d546d9484`, 18 Rohdateien,
50 Pakete × 50 komplexe Unterträger → Amplituden, sechs Klassen,
BatchNorm → LSTM → Dense(6, softmax).

Für die erste Referenz wird **`har_rnn_34` ohne Kompression** festgelegt:
eine LSTM-Schicht mit 34 Zuständen; rechnerisch 11.970 Parameter insgesamt,
davon 11.870 trainierbar. Dies ist eine begründete Auswahl aus den offiziellen
neun Größen, keine Behauptung einer von den Autoren als Hauptmodell bestimmten
Konfiguration. Die Zahl ergibt sich aus den Keras-LSTM-, BatchNorm- und
Dense-Parameterformeln, nicht aus einem neuen Trainingslauf.

Eine **exakte Reproduktion der publizierten ungefähr 95 % Accuracy** ist damit
noch nicht zugeordnet: Beide Papers beschreiben 100 × 48 Eingaben, die
verifizierten Artefakte 50 × 50. Kein unbelegtes Ergebnisziel übernehmen.

Maschinenlesbares Protokoll: [reference_protocol.json](reference_protocol.json).
Dateizuordnung: [data_assignment.csv](data_assignment.csv), zusätzlich JSON.

## Publikationen und Codeversion

| Material | Nachweis | Konsequenz |
|---|---|---|
| Workshop 2024, *On-Device Deep Learning for IoT-based Wireless Sensing Applications* | Abschnitt III.B: 100 × 48, fünf Personen, vier Orte; LSTM als RNN | ursprüngliche wissenschaftliche Referenz, Eingabeform weicht vom Code ab |
| Artefaktpaper 2024, *ARTIFACT: On-Device Deep Learning for IoT-based Wireless Sensing Applications* | Abstract und Abschnitte II–IV verbinden GitHub, Drive-Daten und gespeicherte Modelle ausdrücklich mit dem Workshop | öffentliche Artefakte gehören zum Workshop-Projekt; kein eigener Nachweis identischer Paper-Eingaben |
| Journal 2025, *WISDOM: A framework for scaling on-device Wi-Fi sensing solutions*, DOI 10.1016/j.adhoc.2025.103915 | Abschnitt 3.2/Fig. 4: weiterhin 100 × 48, gleiche Klassen-/Personenbeschreibung | die Journalfassung löst die Dimensionsabweichung nicht auf |
| Öffentlicher Git-Branch `master` | HEAD weiterhin `577ca900…`, 26.04.2024; alle zwölf erreichbaren Commits geprüft | kein separater veröffentlichter Journal-Branch in der abgerufenen Branchliste |
| Alle zwölf historischen RNN-/Preprocessing-Dateien | jeweils Fensterlänge 50 und Auswahl `6:31` + `33:58` = 50 Unterträger | keine passende 100 × 48-Version in dieser öffentlichen Git-Historie gefunden |

Quellen:

- https://sense.cse.iitm.ac.in/wisdom/
- https://sense.cse.iitm.ac.in/wisdom/docs/wisdom_workshop.pdf
- https://sense.cse.iitm.ac.in/wisdom/docs/artifact.pdf
- https://cse.iitm.ac.in/~ayon/files/chakraborty_wisdom_adhoc25.pdf
- https://github.com/senselab-iitm/wisdom/tree/577ca900e4048d7a0b914d763049841d546d9484

Die drei PDFs liegen lokal. `fetch_manifest.json` hält URL, Größe und SHA-256
fest. Die beiden lokalen Kopien des Workshop-PDFs sind byteidentisch und
teilen sich per Hardlink eine Datei. Die bisherigen Pfade bleiben nutzbar.
Git-Historie und Branchliste sind als JSON gespeichert. Revisionen und
SHA256 der damals geprüften historischen Skripte stehen in
`history_fetch_manifest.json`. Die Originalskripte werden im öffentlichen
Abgabestand nicht mitgeliefert; ihr Bezug ist in der
[Quellenanleitung](../../../../../../docs/reference_sources.md) beschrieben.
Der damals lokal geprüfte RNN-Code stimmte per SHA256 mit der erneut geladenen
HEAD-Datei überein.

## Datenbestand und Klassen

Vier öffentliche Ortsverzeichnisse enthalten zusammen **26 Rohdateien**:

| Ort | Gelistete Dateien | Im originalen RNN-Training ausgewählt |
|---|---:|---:|
| Lab | 7 | 6 |
| Corridor | 6 | 6 |
| Parking | 7 | 6 |
| Yard | 6 | 0 |
| Gesamt | 26 | 18 |

Die beiden zusätzlichen Dateien sind `lab_walking_fast_…` und
`parking_walking_fast_…`; beide werden vom veröffentlichten Trainingsskript
nicht referenziert. Für eine Code-Reproduktion weder sie noch Yard hinzufügen.
Alle **18/18 Dateinamen** aus `annotations_for_files` sind in der öffentlichen
Liste vorhanden. Das wurde programmgesteuert gegen das per AST eingelesene
Originaldictionary geprüft, einschließlich der Klassenlabels.

| Klassen-ID im Code | Aktivität |
|---|---|
| 0 | empty |
| 1 | standing |
| 2 | sitting |
| 3 | sittingupdown |
| 4 | jumping |
| 5 | walking |

`data_assignment.csv` enthält Dateiname, Ort, Aktivität, Klassen-ID,
Originalauswahl, Drive-ID und öffentlichen Link. Die HTML-Listen und daraus
extrahierten JSON-Listen bleiben als Nachweise erhalten. Verzeichnisinventar
ist kein vollständiger Dateiinhalts-/Zeitstempelaudit.

**Personen und Wiederholungen:** Das Artefaktpaper sowie `har_readme.md`
beschreiben Dateinamen als Ort + Aktivität + Aufnahmezeit. Die geprüften
Verzeichnisbäume und Metadaten bieten keine Zuordnung zu Personen oder einzelnen
30-s-Wiederholungen innerhalb der Dateien. `subject_id` und `trial_id` bleiben
deshalb ausdrücklich leer. Die Paperangabe fünf Personen erlaubt weder eine
Zuordnung anhand der Reihenfolge noch ein verifiziertes LOSO-Protokoll.

## Direkte Gegenprüfung gespeicherter Modelle

Die öffentliche Keras-Ablage enthält `rnn_run1`, `rnn_run2`, `rnn_run3`;
jeweils neun Grundarchitekturen und Varianten für Clustering, Sparsity und
deren Kombination (je 36 gelistete Modellordner).

Fünf tatsächlich geladene `keras_metadata.pb` wurden als Daten gelesen,
ohne Modelle zu laden oder fremden Code auszuführen:

| Lauf | Modell | Eingabe | Keras | Architektur |
|---|---|---|---|---|
| run1 | har_rnn_2 | (None, 50, 50) | 2.13.1 | BatchNorm → LSTM(2) → Dense(6) |
| run1 | har_rnn_34 | (None, 50, 50) | 2.13.1 | BatchNorm → LSTM(34) → Dense(6) |
| run2 | har_rnn_2 | (None, 50, 50) | 2.13.1 | BatchNorm → LSTM(2) → Dense(6) |
| run3 | har_rnn_2 | (None, 50, 50) | 2.13.1 | BatchNorm → LSTM(2) → Dense(6) |
| run3 | har_rnn_34 | (None, 50, 50) | 2.13.1 | BatchNorm → LSTM(34) → Dense(6) |

Dateihashes, Drive-IDs und extrahierte Konfigurationen:
`saved_models_summary.json` sowie die zugehörigen PB-/JSON-Dateien.
Metadaten enthalten neben dem äußeren Modellobjekt ein verschachteltes
Konfigurationsobjekt; dies ist keine zweite unabhängige Modellprüfung.
LSTM-Dropout und recurrent_dropout sind in diesen fünf Modellen jeweils null.
Die exakte TensorFlow-Version ist daraus nicht belegt.

Der aktuelle Trainingscode schreibt nach `rnn_run4`. Dieser Lauf ist in der
geprüften öffentlichen RNN-Hauptebene nicht gelistet. Verzeichnisnamen sind
kein Nachweis bestimmter Zufallsseeds oder einer Zuordnung zu Paperkurven.
Beim Abruf des gelisteten run2/har_rnn_34-Ordners wurden keine Dateizeilen
extrahiert; dessen Metadaten werden daher nicht als geprüft gezählt.

## Das konkret zu reproduzierende Codeprotokoll

- Roh-IQ → 64 komplexe Werte → Unterträgerbereiche `6:31`, `33:58`.
- Je Rohdatei erste/letzte 1.500 gültige Pakete entfernen, danach
  nichtüberlappende 50er-Fenster; unvollständiges Endfenster entfällt.
- Betrag als float32; Clipping am 99. Perzentil aller zusammengestellten Daten
  **vor** der Aufteilung, entsprechend Originalcode.
- Zwei `train_test_split` mit `random_state=1`: 90/10, dann 90/10 des
  Trainingsrests → ungefähr 81/9/10 Train/Val/Test (Rundung nach sklearn).
- BatchNorm → LSTM(34) → Dense(6, softmax), Adam mit Keras-Defaults,
  categorical crossentropy, Batch 8, maximal 100 Epochen.
- EarlyStopping auf Val-Loss, min_delta 0.0001, Patience 10,
  start_from_epoch 5, beste Gewichte wiederherstellen.
- Initialisierungsseed wird im Originalskript nicht gesetzt.
- Zeitstempel bleiben für eine spätere native Variante parallel erhalten;
  das offizielle LSTM erhält sie nicht als Eingangsmerkmal.

Dies beschreibt eine **Code-/Artefaktreproduktion**. Ein Wechsel zu 100 × 48,
anderen Orten, aufnahmedisjunkten Splits oder ausschließlich im Training
bestimmtem Clipping ist ein separat dokumentierter Versuch. Insbesondere
belegt der Originalsplit keine Generalisierung auf neue Aufnahmen oder Personen.

## Verbleibende Grenze der Zuordnung

Gesichert sind Datenliste → Klassen → öffentliche Verarbeitung → Architektur
und deren Eingabeform in fünf gespeicherten Modellen. Nicht gesichert sind
Personen-/Wiederholungslabels, exakte Paper-Testfenster, Initialisierungsseeds
und die Zuordnung einer konkreten veröffentlichten Accuracy zu diesen Gewichten.
Es wurde kein neuer eigener Accuracy-Wert gemessen.

Ein erster LSTM-Lauf auf Basis des oben fixierten Codeprotokolls ist damit
konkret definierbar. Eine Zusage exakter Paper-Reproduktion oder strikten LOSO
würde zusätzliche, derzeit öffentlich nicht zugeordnete Angaben erfordern.
