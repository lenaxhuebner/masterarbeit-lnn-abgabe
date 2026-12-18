# Zeitkontrollen über fünf Zielpersonen

## Abgeschlossener verkürzter Pilot

Der unten beschriebene Gesamtplan wurde zurückgestellt. Die ursprüngliche
Queue wurde nach dem Lauf für Ziel 1/Seed 10 ohne Embedding mit konstantem
direktem CfC-Zeitabstand gestoppt. Die begrenzte Fortsetzung mit
`scripts/queue_nfsfi_one_hour.py` umfasste anschließend nur Ziele 2 und 3,
Seed 10, GRU ohne Embedding sowie CfC ohne Embedding mit echten und konstanten
Zell-Zeitabständen (sechs Bedingungen).

Die begrenzte Fortsetzung wurde ohne feste Deadline ausgeführt. Alle sechs
Folgeversuche sind abgeschlossen; das Trainingsbudget beträgt jeweils
50 Pretraining- und 200 Finetuning-Epochen. Die Dateinamen
`one_hour_plan.json` und `one_hour_status.json` bleiben zur Fortschrittsverfolgung
erhalten, enthalten aber keine aktive Deadline mehr.

Abschlussstatus: `one_hour_status.json`, Prozesslog: `one_hour_queue.log`.
Ein `STOP_ONE_HOUR` verhindert weitere Starts der begrenzten Fortsetzung.
Die große Queue bleibt danach gestoppt und wird nicht automatisch fortgesetzt.

## Ursprünglicher Gesamtplan (zurückgestellt)

Erweiterung der vorhandenen Untersuchungen auf Zielpersonen 2–5, Seeds 10/11/12.
Zusätzlich wird die fehlende Kontrolle mit null gesetztem Embedding und
konstantem direktem CfC-Zeitabstand für Zielperson 1 ergänzt.

## Bedingungen pro Zielperson und Seed

| Bedingung | Modell | 16 Zeit-Embeddingkanäle | direkter Zeitabstand |
|---|---|---|---|
| gru_native | GRU | original | ignoriert |
| cfc_native | CfC | original | echt |
| gru_no_embedding | GRU | null | ignoriert |
| cfc_no_embedding | CfC | null | echt |
| cfc_constant_cell | CfC | original | konstant |
| cfc_constant_all | CfC | aus konstantem Intervall neu berechnet | konstant |
| cfc_no_embedding_constant | CfC | null | konstant |

Insgesamt 105 Bedingungen: 42 bereits vollständig vorhandene Referenzläufe
werden nach Prüfung von Seed, Modell, Readout, Hyperparametern, Split-IDs
und Trainingsbudgets unverändert wiederverwendet. Neu: 60 Läufe für Ziele
2–5 und drei fehlende Kontrollläufe für Ziel 1, insgesamt 63 Trainings.

Die Referenzdateien bleiben an ihrem bisherigen Ort. `protocol.json`
enthält deren exakte Pfade. Kein erneuter Download und kein Überschreiben
früherer Ergebnisse.

Alle Modelle verwenden Mean Pooling und identische vorab fixierte Splits
je Zielperson. Drei Seeds pro Bedingung, 50 PT-/200 FT-Epochen. PT:
GRU lr0,001 / WeightDecay0,01, CfC lr0,0001 / WeightDecay0,001.
FT unverändert MLP lr0,003, rekurrente Zelle lr0,0009, WeightDecay0,001,
600 Quell-Replaybeispiele, eingefrorene Projektion und Klassifikator.
Auswahl jeweils über Validierungsverlust, Zieltest erst nach FT-Auswahl.

Die konstante Zeitspanne wird ausschließlich aus positiven Intervallen im
Quelltraining der jeweiligen Zielaufteilung berechnet. Erster und gepaddeter
Abstand sind null. Bei entfernten Embeddings werden gültige Zeilen in den
ersten16 Kanälen auf null gesetzt; Padding bleibt -1 und die354 übrigen
Signalmerkmale bleiben exakt erhalten. Eingabedimension und Parameterzahl
ändern sich nicht. `preflight.json` prüft alle fünf Transformationsmodi,
Trainingsstatistik und Erhalt von Signalen/Padding.

Der direkte Vergleich `cfc_no_embedding` gegen
`cfc_no_embedding_constant` isoliert echte gegenüber konstanten direkten
Zell-Zeitabständen, ohne dass das Embedding originale Abstände verrät.
Die erste Variante ist gegenüber GRU ohne Embedding weiterhin eine Änderung
von Architektur und explizitem Zeitzugriff. Eine Aussage über künstlichen
Paketverlust wird mit diesen Versuchen nicht getroffen.

## Betrieb und Auswertung

```bash
cat results/nfs_fi/time_controls_multi_target/queue_status.json
tail -f results/nfs_fi/time_controls_multi_target/queue.log
```

Das aktuelle Epochenlog ist im Feld `log` von `queue_status.json` verlinkt.
`STOP_AFTER_CURRENT` verhindert weitere Starts nach dem laufenden Training.
Exklusives Queue-Lock, 1GiB Diskreserve, Start ab3GiB freiem GPU-Speicher,
Allocatorlimit40Prozent. Fehler werden gespeichert; unabhängige Jobs laufen
weiter, unvollständige Ergebnisse werden nicht überschrieben.

`summary.json` wird nach jedem Lauf aktualisiert: alle Testmetriken,
gewählte Vortrainingsergebnisse, Mittelwert/Stichprobenstandardabweichung
über Seeds je Zielperson/Bedingung, gleich gewichtete Personenmittel,
gepaarte Differenzen zu nativen Referenzen sowie echter gegenüber
konstantem direktem CfC-Zeitabstand ohne Embedding. Partialwerte sind durch
die Anzahl abgeschlossener Bedingungen erkennbar.

Einschränkungen: explorativ wiederverwendete Tests, unveränderte offizielle
Normalisierung vor dem Split, nur Domains1–5 statt aller Umgebungen,
unterschiedliche Hyperparametersuchbudgets. Ziel4 hat148 Anpassungs- und40
Validierungsbeispiele statt240/60 sowie sehr kleine Klassen; Ergebnisse
werden separat ausgewiesen und im Personenmittel gleich gewichtet.
