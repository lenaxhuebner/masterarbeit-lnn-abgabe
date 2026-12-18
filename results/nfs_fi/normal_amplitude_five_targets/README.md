# Hauptvergleich mit normalen Amplituden

Fünf Zielpersonen, Seeds 10–12, unveränderte vorhandene Splits. Eingabe sind die
117 veröffentlichten Amplitudenmerkmale ohne zusätzliche Normalisierung,
Differenzen, Zeit-Embedding oder künstliche Paketverluste. Gemeinsames Mean-Pooling.
Die veröffentlichte domänenweise Skalierung bleibt eine Einschränkung.

1. GRU98 (76.130 Parameter) gegen CfC mit echten Zeitabständen (76.362 Parameter):
   60 Validierungssuchen und 20 Wiederholungen, insgesamt 80 Trainings.
2. CfC mit konstantem Paketabstand (Mittel der positiven Source-Train-Abstände):
   30 Validierungssuchen und 10 Wiederholungen, insgesamt 40 Trainings.

Je Modell und Zielperson sechs Kandidaten mit Seed 10: Lernratenfaktoren
0,3 / 1 / 3 und Vortrainings-Weight-Decay 0,001 / 0,01. GRU-Basislernrate im
Vortraining 0,001, CfC 0,0001; gemeinsame Basislernraten bei der Anpassung:
Paket-MLP 0,003 und rekurrenter Teil 0,0009. Der Faktor multipliziert alle drei
Lernraten. Weight-Decay bei der Anpassung bleibt 0,001.

Alle Trainings erhalten 50 Vortrainings- und 200 Anpassungsepochen. Auswahl nach
Source-Validierungsverlust im Vortraining und Target-Validierungsverlust bei
der Anpassung. Alle Einstellungen einer Stufe werden vor deren Testauswertung
festgeschrieben. Seeds 11 und 12 wiederholen die gewählte Einstellung.
Keine zusätzlichen Seed-10-Trainings nach der Auswahl. Bestehende Testresultate
werden für die Auswahl nicht wiederverwendet. Testsplits sind aus früheren
Untersuchungen bereits bekannt; dies bleibt ein explorativer Vergleich.

Fortschritt:

```bash
tail -f results/nfs_fi/normal_amplitude_five_targets/queue.log
```

`queue_status.json` nennt den aktuellen Lauf und dessen Epochenprotokoll unter
`jobs/*.log`. `summary.json` sammelt Ergebnisse nach erfolgter Testauswertung.
`protocol.json` enthält Parameterzahlen, Einstellungen und Quelltext-Prüfsummen;
`source_snapshot/` sichert die Skripte. `initialization/` enthält ausdrücklich
untrainierte Referenzen zur Prüfung gemeinsamer Anfangsgewichte.

Die Warteschlange läuft sequenziell mit einer eigenen Sperre, mindestens 3 GiB
freiem GPU-Speicher vor einem Start und 1 GiB freier Festplattenreserve.
Eine Datei `STOP_AFTER_CURRENT` in diesem Verzeichnis stoppt nach dem laufenden
Arbeitsschritt. Grobe anfängliche Laufzeitschätzung: 10–15 Stunden, abhängig von
GPU-Auslastung. Ein Vorbereitungsfehler beim ersten Start wurde vor dem ersten
Training korrigiert und in `initial_preparation_failure.json` dokumentiert.
