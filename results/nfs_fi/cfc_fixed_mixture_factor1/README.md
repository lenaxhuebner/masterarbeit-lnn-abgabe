# Feste CfC-Mischung mit Faktor 1

Ergänzung der Komponentenkontrollen für Zielperson 1 mit
Amplitudendifferenzen, Mean-Pooling, 64 Zustandsdimensionen und Backbone128.
Gate fest 0,5; beide Gate-Köpfe entfernt, Gesamtparameterzahl 59.978.

Faktor 1 ist vorab festgelegt; es erfolgt keine neue Lernratensuche.
PT-Lernrate 0,0001, FT-Lernraten 0,003 für den Paket-MLP und 0,0009 für den
rekurrenten Teil. PT-/FT-Weight-Decay jeweils 0,001. Je 50 PT-/200 FT-Epochen.
Gleiche Aufteilung, Checkpointwahl und Trainingsbedingungen wie die übrigen
CfC-Komponentenkontrollen bei Faktor 1. Die echten Zeitabstände bleiben in
den Daten vorhanden, werden von der festen Mischung jedoch nicht verwendet.

Seed 10: vorhandenes Training aus
`cfc_gate_ablation_differences/search/seed_10/cfc_fixed_half_lr1p0`
wiederverwendet; Checkpoint und Provenienz hier kopiert, Original unverändert.
Einmalige Testauswertung des nach Validierung gewählten Checkpoints.
Seeds 11 und 12: zwei neue Trainings mit direkter abschließender Testauswertung.
Die bisherige Faktor-3-Auswertung bleibt getrennt erhalten. Tests sind aus
früheren Experimenten bekannt; dies ist eine explorative Ergänzung.

`summary.json` sammelt Accuracy und Macro-F1 sowie Mittelwert und
Stichprobenstandardabweichung über die verfügbaren Seeds. Ein vollständiges
Drei-Seed-Ergebnis liegt erst bei `completed=3` vor.
`protocol.json` enthält Konfiguration und Prüfsummen;
`source_snapshot/` die verwendeten Skripte.

```bash
tail -f results/nfs_fi/cfc_fixed_mixture_factor1/queue.log
```

Aktuelle Epochen stehen in `seed_11.log` bzw. `seed_12.log`.
Voraussichtliche Gesamtdauer anfangs 15–20 Minuten, aus dem bisherigen
Faktor-1-Lauf geschätzt, abhängig von GPU-Auslastung. Die Warteschlange
startet ab 2 GiB freiem GPU-Speicher und hält 1 GiB Plattenreserve frei.
`STOP_AFTER_CURRENT` stoppt zwischen Jobs.
