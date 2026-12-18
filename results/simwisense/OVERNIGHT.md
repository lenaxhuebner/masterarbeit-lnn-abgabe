# Modellvergleich: MLP–LSTM, MLP–CfC, MLP–AutoNCP und MLP–LTC

Der Vergleich umfasst die abgeschlossenen LSTM-Referenzen sowie neue
CfC-, AutoNCP- und LTC-Läufe. Die zunächst vorgesehene Queue `overnight_lstm_repeat` wurde vor dem ersten neuen
Training beendet (Status `cancelled`). Stattdessen führte die Queue
`results/simwisense/overnight_ltc` nach CfC/AutoNCP die LTC-Läufe mit den
Seeds 42, 43 und 44 seriell aus. Beide Modellqueues sind abgeschlossen.
Die bisherigen LSTM-Referenzen bleiben erhalten.
Es sind neun neue Trainingsläufe: drei CfC, drei AutoNCP, drei LTC.

LTC nutzt die vorhandene `LTCClassifier`-Implementierung, Hidden128,
eine Schicht und sechs ODE-Unfolds, mit letztem Zustand und linearem Ausgabekopf.
Gemeinsamer MLP, Daten, Splits und Trainingsparameter wie unten; native
Zeitdifferenzen in Sekunden, nur die bereits vorhandene LTC-interne Untergrenze
von1e-6 Sekunden schützt vor Division durch null am ersten Messpunkt.
Kein zusätzliches Signalpreprocessing. LTC hat138.804 Tensorparameter;
Forward-/Backward-Test mit endlichen Werten erfolgreich.
Der andere Ausgabekopf ist als Architekturunterschied zu beachten.
LTC-Ergebnisse, Mittelwert und Standardabweichung stehen separat in `overnight_ltc/summary.json`; die ursprüngliche Drei-Modell-Zusammenfassung
enthält weiterhin LSTM/CfC/AutoNCP.

```bash
cat results/simwisense/overnight_ltc/status.json
```

Queue für CfC und AutoNCP: `scripts/queue_simwisense_overnight.py`.
Je Modell drei Trainingsseeds42,43,44. Die drei abgeschlossenen LSTM-Läufe
werden übernommen. Sechs neue Läufe wurden seriell ausgeführt:
CfC42, AutoNCP42, CfC43, AutoNCP43, CfC44, AutoNCP44.

Gemeinsam: derselbe Paket-MLP (484→64→32, GELU, Dropout0,1), Hidden128,
20 Klassen, Batch64, Adam0,001, maximal100 Epochen, EarlyStopping
patience20/min_delta0,001; ReduceLR patience15/factor0,5/min_lr0,0001.
Unveränderte Rohwerte und bestehende Fenster; dieselben Train-/Val-/Test-CSVs.
Die Quelldateien werden gegen die CNN-Hashes geprüft. Auswahl des Checkpoints
nach Validierungsverlust. Alle Tests verwenden dieselben19.712 Fenster.

LSTM und dichtes CfC verwenden die vorhandene gemeinsame Sequenzaggregation.
Das dichte CfC verwendet lecun_tanh, Backbone32 und zwei Backbone-Schichten.
Das vorhandene AutoNCP-Modell ist ein strukturiert verschaltetes CfC mit
128 Neuronen,20 Motorneuronen, sparsity_level0,2 und festem Wiringseed22222.
Es gibt direkt die letzten Motorlogits aus und hat deshalb einen anderen
Ausgabekopf. Dieser Vergleich isoliert nicht ausschließlich die Verschaltung.
Trainingsseeds ändern Gewichtsinitialisierung, Dropout und Batchreihenfolge;
die AutoNCP-Verschaltung bleibt fest.

Parameter: LSTM126.453, dichtes CfC66.613, AutoNCP94.677
(gezählte trainierbare Tensorparameter, einschließlich gegebenenfalls maskierter
Einträge). Ein Forward-/Backward-Test aller Varianten mit50 Zeitschritten,
Eingabe484, Ausgabe20 und endlichen Gradienten war erfolgreich.

Die kontinuierlichen Modelle erhalten echte PCAP-Zeitdifferenzen in Sekunden,
erster Schritt0. Keine Zeitskalierung oder Signalnormalisierung hinzugefügt.
Das LSTM ignoriert Zeitdifferenzen. Ein einzelner gemeinsamer Lernratensatz
stellt keine modellabhängige Hyperparameteroptimierung dar.

```bash
cat results/simwisense/overnight_three_models/status.json
tail -f results/simwisense/runs/Classroom_m1_242_mlp_cfc_lr001_ep100_pat20_seed42/train.log
```

`process.json` dokumentiert IDs und Kommandos, `runner_snapshot.py` den Stand
beim Start. Die Queue stoppt bei Fehlern. Eine Datei `STOP_AFTER_CURRENT` im
Queueverzeichnis verhindert den nächsten Start, ohne den aktiven Lauf zu beenden.
Abgeschlossene Ergebnisse bleiben erhalten. `partial_results.json` enthält
fertige Läufe, am Ende `summary.json` Mittelwert und Stichprobenstandardabweichung
pro Modell. Der bereits betrachtete Testsplit ist keine neue unabhängige Prüfung.

Weitere vorgeschlagene Versuche, noch nicht Teil dieser Queue: echte gegenüber
konstanten Zeitabständen; identische künstliche Einzel-/Burstverluste für alle
Modelle. Erstere prüfen Zeitnutzung, Letztere Robustheit. Zusätzliche Trainings-
und Augmentationsbedingungen sollten vor dem nächsten Testvergleich festgelegt
werden.
