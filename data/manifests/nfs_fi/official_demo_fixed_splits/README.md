# Feste Aufteilungen der NFS-Fi-Referenzversuche

Die Dateien `target_01.json` bis `target_05.json` enthalten die fünf
unterschiedlichen Aufteilungen aus den Vergleichen auf Basis der offiziellen
Demo. Sie ersetzen 152 byteidentische Kopien in den Ergebnisordnern. Die
bisherigen Dateipfade bleiben als relative symbolische Links erhalten.

Die Inhalte wurden unverändert übernommen. Vorverarbeitung, Sample-Reihenfolge,
Labels, Replay-Auswahl und Train-/Validierungs-/Testzuordnung bleiben erhalten.
Die Aufteilungen sind unabhängig von der Wahl des Modells und des
Trainings-Seeds; gleiche Aufteilungen sind keine zusätzlichen unabhängigen
Datenaufteilungen.

| Zieldomäne | Quelltraining | Quellvalidierung | Replay | Zieltraining | Zielvalidierung | Zieltest |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4710 | 543 | 600 | 240 | 60 | 1057 |
| 2 | 4417 | 512 | 600 | 240 | 60 | 1381 |
| 3 | 4601 | 532 | 600 | 240 | 60 | 1177 |
| 4 | 5294 | 609 | 600 | 148 | 40 | 519 |
| 5 | 4682 | 540 | 600 | 240 | 60 | 1088 |

Replay ist eine Teilmenge des Quelltrainings und darf nicht zur Gesamtzahl
addiert werden. Diese fünf Demo-Domänen sind von den 19 Gruppen-Folds der
anderen NFS-Fi-Pipeline zu unterscheiden.

`provenance.json` dokumentiert Prüfsummen, Samplezahlen und die bisherigen
Ergebnispfade. Die gemeinsamen Splitdateien sind feste Versuchseingaben.
Für neue Aufteilungen neue Dateien anlegen, statt diese Dateien zu ändern.
