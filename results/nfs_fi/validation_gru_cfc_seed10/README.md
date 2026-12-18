# NFS-Fi: GRU–CfC mit separater Zielvalidierung

Am 27.10.2026 gestarteter eigener Modellvergleich im Anschluss an die
abgeschlossene Original-Demo. Beide Modelle werden vollständig neu trainiert.
Kein Abbruch bei90 % und keine Checkpointwahl anhand des Tests.
Ein Trainingsseed10, gemeinsamer fester Split.

## Aufteilung und Auswahl

| Teilmenge | Samples | Zweck |
|---|---:|---|
| Quellen2–5, Training | 4.710 | Vortraining |
| Quellen2–5, Validierung | 543 | Auswahl des Vortrainingscheckpoints |
| Zielperson1, Training | 240 |24 je Klasse zur Anpassung |
| Zielperson1, Validierung | 60 |6 je Klasse zur Checkpointwahl |
| Zielperson1, Test | 1.057 | Schlussauswertung nach Auswahl |
| Quell-Replay | 600 | dieselben60 je Klasse wie im Demo |

Alle ursprünglichen Zuordnungen werden aus dem gespeicherten Demolauf
übernommen. Nur dessen300 Ziel-Anpassungssamples werden mit eigenem
Splitseed20261027 klassenweise24/6 aufgeteilt. Keine ursprünglichen
Testbeispiele werden zur neuen Zielvalidierung umgewidmet. Identische
IDs und Reihenfolge für beide Modelle; Disjunktheit und Klassenbalance
werden vor Trainingsstart geprüft. `splits.json` ist die feste Zuordnung.
Der Replaybestand ist vollständig Teil der Quelltrainingsmenge.

Vortraining:50 Epochen, Auswahl nach niedrigstem Quellvalidierungsverlust.
Anpassung: anschließend200 Epochen, Auswahl nach niedrigstem
Zielvalidierungsverlust. Beide Phasen laufen ihr festes Budget vollständig
durch, ohne EarlyStopping. Nur dieser final ausgewählte FT-Checkpoint wird
auf dem Zieltest ausgewertet. Vortraining und FT verwenden eigene getrennte
Validierungsziele, keine Testschwelle.

## Architektur und Zeitinformation

Original-Merkmale370/Paket, Original-MLP370→128→64, Projektion64→32→32,
zehn Klassen. ReLU/InstanceNorm/Dropout und letzter gültiger Zustand
bleiben erhalten. Es findet keine zeitliche Mittelung oder Interpolation statt.

- GRU: Originalzelle, Hidden64, eine Schicht,84.170 Parameter.
- CfC: Austausch der GRU durch tatsächliche `ncps.torch.CfCCell`, Hidden64,
  mode default, lecun_tanh, Backbone128×1, kein Backbone-Dropout,
  insgesamt108.746 Parameter. Kein Mixed Memory. Das Parameterbudget ist
  nicht angeglichen. Padding-Zustände werden nicht übernommen.

Beide erhalten dieselben offiziellen370 Merkmale einschließlich16 Zeit-
Embeddingmerkmalen. CfC erhält zusätzlich native Zeitdifferenzen in Sekunden,
erster Abstand0. Damit isoliert der Vergleich Architektur plus expliziten
Zeitzugriff, nicht ausschließlich die Zellgleichung bei identischer Information.

Die Zeitwerte stammen aus dem vorhandenen relativen float32-Paketzeitcache.
Vor Start wurde die Zuordnung für alle6.610 Samples aus Domains1–5 anhand
von Anzahl, Labels und sämtlichen16 Zeit-Embeddingkanälen überprüft.
Maximale Embeddingabweichung ca.1,1e-6 durch die Cache-Rundung; keine Sequenz
dieser fünf Domains ist länger als240 Pakete. `data_verification.json`
dokumentiert die wiederholte Laufprüfung einschließlich Hashes. Keine neue
Rohdatenübertragung und keine Verwendung der abweichenden Cache-Signalmerkmale.
Nur die Cachezeiten werden mit den offiziellen Demo-Eingaben kombiniert.

## Training

Batch64; AdamW0,001 und WeightDecay0,01 im Vortraining. Zur Anpassung
werden Projektion und Klassifikator eingefroren (Dropoutverhalten wie im
Original), MLP lr0,003 und zeitliche Zelle lr0,0009, WeightDecay0,001.
Wie im Demo addiert sich der Replay-CE zum Ziel-CE, Quellbatch128.
Unveränderte zehn Klassen, keine fehlenden Anpassungsklassen, keine
zusätzlichen Paketverluste, keine modellabhängige Hyperparametersuche.

Gemeinsame MLP-/Projektions-/Klassifikator-Anfangsgewichte und Split-Hashes
werden zwischen beiden Läufen geprüft. Batchreihenfolgen verwenden je
Datenmenge feste eigene Generatoren. GRU/CfC-Zellinitialisierungen sind
architekturspezifisch; gleiche Seeds bedeuten keine identischen Zellgewichte.

## Status und Ausgaben

Queue `scripts/queue_nfsfi_validation_comparison.py`: zuerst gemeinsame
Präparation, dann GRU, dann CfC, jeweils neu. GPU parallel zum vorhandenen
EHUNAM-Versuch; Start nur bei mindestens3GiB frei, Allocatorlimit40 %,
CPU-Threads4. Laufzeiten sind keine isolierten Geschwindigkeitsbenchmarks.
Bestehende Demomodelle und Ergebnisse bleiben erhalten.

```bash
cat results/nfs_fi/validation_gru_cfc_seed10/queue_status.json
tail -f results/nfs_fi/validation_gru_cfc_seed10/gru.log
tail -f results/nfs_fi/validation_gru_cfc_seed10/cfc.log
```

Pro Modell unter `gru/` bzw. `cfc/`: `status.json`, `config.json`,
`metrics.jsonl`, beste PT-/FT-Checkpoints, `results.json` und Testvorhersagen.
Abschließend `comparison.json`. Ein `STOP_AFTER_CURRENT` im Queueordner
verhindert den nächsten Lauf, beendet aber keine aktive Präparation/Training.
Fehler werden protokolliert und stoppen die Queue.

Vorabprüfung: beide Forward-/Backward-Pfade endlich, Padding-Invarianz,
GRU unabhängig von separatem dt, CfC reagiert auf dt, Split disjunkt und
24/6 je Klasse; Details `model_preflight.json`.

## Grenzen

Der Zieltest wurde im früheren Demolauf bereits mehrfach betrachtet. Dieser
Versuch bleibt deshalb explorativ und kein vollständig unberührter
Abschlusstest. Offizielle Domain-Normalisierung vor dem Split bleibt erhalten;
keine vollständig bereinigte Rohdatenpipeline behaupten. Die FT-Trainingsmenge
ist mit24 statt30 Beispielen/Klasse kleiner als im Demo. Ergebnisse sind weder
direkt dieselbe Demo-Bedingung noch die WiAnchor-Hauptreproduktion.
Nur eine Zielperson und ein Trainingsseed; keine Mehrpersonen-Mittelwerte.
