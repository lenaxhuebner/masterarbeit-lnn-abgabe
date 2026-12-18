# Gemischter Vergleich: Classroom und Office, drei Zielpositionen

Dieser Vergleich wurde vorbereitet, aber am 21.10.2026 vor dem Training
abgebrochen. Die folgenden Abschnitte beschreiben den geplanten Ablauf.
Abschlussstatus und Datenbestand: [Versuchsübersicht](README.md).
Queue: `scripts/queue_simwisense_mixed.py`.
Reihenfolge: ursprüngliche CfC-/AutoNCP-Queue → LTC-Queue → zusätzliche
Aufbereitung → gemischte LSTM-/CfC-Läufe für Seeds42,43,44.
Die zusätzliche LSTM-Wiederholungsqueue bleibt abgebrochen.

## Umfang und tatsächlicher Split

Alle20 Aktivitäten, beide im Archiv vorhandenen Räume (Classroom und Office)
und alle drei zugeordneten Zielpersonen-/Empfängerpositionen m1,m2,m3 werden
gemischt. Kitchen fehlt im geprüften Archiv. Die Personenidentität über
Raumwechsel hinweg ist nicht unabhängig bestätigt; dies ist kein Test auf
unbekannte Personen und kein Nachweis zusätzlicher sechs verschiedener Personen.

Pro Raum/Empfänger/Aktivität ist nur eine längere PCAP-Datei vorhanden.
Ein Split ganzer Dateien würde hier Klassen aus den Teilmengen entfernen.
Stattdessen werden die gültigen Zielpersonenabschnitte aus dem Autorencode
verwendet: m1 proportional5–240, m2 245–485, m3 490–730 auf dessen814er-Achse.
Die Originalunterbrechungen425–427 bzw.670–672 bleiben ausgeschlossen.
Die Achse ist proportional zur Paketanzahl, keine exakt gemessene Sekundenskala.

Jeder Zielabschnitt wird chronologisch60/20/20 in Training/Validierung/Test
geteilt. An beiden Rändern jedes Blocks werden zusätzlich zwei proportionale
Einheiten verworfen (vier zwischen benachbarten Blöcken). Innerhalb jedes Blocks
werden ganze, nichtüberlappende50-Paket-Fenster gleichmäßig ausgewählt.
Die drei Zielrunden belegen getrennte Abschnitte; ungekennzeichnete Signale
anderer Empfänger derselben Zielrunde werden nicht als zusätzliche Beispiele
verwendet. Vor Freigabe zum Training werden die tatsächlichen PCAP-Zeiten
aller ausgewählten Fenster je Raum/Aktivität über die Empfänger hinweg auf
überlappungsfreie Splits mit mindestens100ms Abstand geprüft. Bei Konflikten
stoppt die Aufbereitung. Eine unabhängige Hardware-Uhrensynchronisierung ist
damit weiterhin nicht nachgewiesen.

Wegen begrenzten Speichers gilt eine ausgewogene Obergrenze pro Kombination:

| Split | Fenster je Raum/Position/Aktivität | Gesamt |
|---|---:|---:|
| Training | 120 | 14.400 |
| Validierung | 40 | 4.800 |
| Test | 40 | 4.800 |

Das ist ein begrenzter gemischter Versuch, keine Verwendung aller verfügbaren
Fenster. Alle Aufnahmen/Bedingungen sind enthalten. Die Originalpaketfolge
innerhalb jedes gewählten Fensters bleibt unverändert; keine Filterung,
Interpolation, Standardisierung oder zeitliche Neuberechnung der Messwerte.
Es gibt weiterhin zeitliche Blöcke derselben langen Aufnahmen in allen Splits;
sie sind keine vollständig unabhängigen Aufnahmen. Dies unterscheidet den
Versuch sowohl von LOSO als auch vom bisherigen einzelnen M1-Paper-Split.
Ergebnisse dürfen deshalb nicht als direkter Leistungsgewinn gegenüber dessen
CNN97,76 % interpretiert werden.

## Aufbereitung und Speicher

20 Classroom/M1-Aufnahmen werden aus dem vorhandenen Cache wiederverwendet.
Für die100 übrigen Aufnahmen sind85.419.272.479 komprimierte Bytes
(ca.85,42GB dezimal) zusätzlich nötig. Gezielt gelesene ZIP-Ranges werden
jeweils zu einer temporären PCAP dekodiert, gegen CRC/Größe geprüft und
mit csiread gelesen. Die ersten100 Pakete jeder neuen A-Aufnahme werden
zusätzlich mit dem Original-C-Decoder verglichen. Nur die ausgewählten Fenster
und ihre Originalzeitstempel werden dauerhaft gespeichert. Die temporäre
PCAP wird erst nach erfolgreicher Extraktion entfernt; vorhandene Rohdaten
und Referenzergebnisse bleiben erhalten. Freier Speicher wird vor jedem neuen
Download gegen Dateigröße plus1,5GiB Reserve geprüft.

Aufbereitung nutzt die vorhandene Python3.11-Umgebung mit csiread; Training
die Projekt-venv mit PyTorch. Sie startet erst nach LTC, um RAM/GPU-Konflikte
zu vermeiden. Vollständige Download-/Decoderprüfung der neuen Aufnahmen ist
noch ausstehend; bei Fehlern starten keine gemischten Trainingsläufe.

Fenster und Provenienz: `data/processed/simwisense/mixed_blocks`.
Split-CSVs und fertige Benchmark-Konfiguration:
`results/simwisense/mixed_blocks`. Der feste Split-/Reihenfolgeseed ist20261019;
Trainingsseeds ändern den Split nicht. Datensätze und CSVs werden gehasht.
Die Aufbereitung kann bereits vollständig gespeicherte Gruppen wiederverwenden.

## Modellläufe

LSTM42, CfC42, LSTM43, CfC43, LSTM44, CfC44 laufen nacheinander.
Vorhandener MLP-Encoder, Hidden128 und gemeinsame Sequenzaggregation;
Lernrate0,001, Batch64, maximal100 Epochen,
EarlyStopping patience20/min_delta0,001. Beste Checkpoints ausschließlich
nach Validierungsverlust. CfC bekommt native Zeitdifferenzen in Sekunden,
LSTM ignoriert sie. Keine zusätzliche Paketverlustsimulation.
Alle Splits sind Vielfache von64, daher werden hier keine Restfenster verworfen.

Ausgaben unter `results/simwisense/runs/Mixed_Classroom_Office_3positions_*`.
Die getrennte Queue erstellt `partial_results.json` und abschließend
`summary.json` mit Mittelwert und Stichprobenstandardabweichung je Modell.

```bash
cat results/simwisense/mixed_queue/status.json
tail -f results/simwisense/mixed_queue/preparation.log
cat results/simwisense/mixed_blocks/preparation_status.json
```

Bei erneuter Ausführung hält die Queue bei Fehlern oder einer ausgefallenen
Vorgängerqueue an. Eine Datei
`mixed_queue/STOP_AFTER_CURRENT` verhindert den nächsten Modellstart;
sie stoppt keine laufende Aufbereitung oder aktiven Trainingsprozess.

Prüfungen beim Einrichten: Syntax aller drei beteiligten Skripte; ausgewählte
Zeitblöcke/Abstände auf echter Aufnahme A; Mixed-CSV-Dataset mit echten Werten
(50×484, Real-/Imaginärachsen, Labels, unveränderte Zeitdifferenzen).
Die vollständige Prüfung über120 Gruppen erfolgt nach dem Download.
