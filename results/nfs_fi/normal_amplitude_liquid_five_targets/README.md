# Abschließender Vergleich: CfC mit AutoNCP und LTC

Erweiterung von `results/nfs_fi/normal_amplitude_five_targets` mit den bereits
untersuchten Liquid-Architekturen. Normale veröffentlichte Amplituden (117
Merkmale), fünf Zielpersonen, Seeds 10–12, exakt dieselben gespeicherten Splits.
Keine zusätzliche Normalisierung, Differenzen, Zeit-Embeddings oder
Verlustaugmentation. Beide Modelle erhalten native Zeitabstände in Sekunden.

Pro Modell und Zielperson sechs Suchkandidaten mit Seed 10: Lernratenfaktoren
0,3 / 1 / 3 und PT-Weight-Decay 0,001 / 0,01. PT-Basislernrate 0,0001;
FT-Basislernraten 0,003 (Paket-MLP) und 0,0009 (rekurrenter Teil); der Faktor
multipliziert alle drei Lernraten. FT-Weight-Decay bleibt 0,001.
50 PT- und 200 FT-Epochen, AdamW, maskiertes Mean-Pooling. Auswahl allein nach
Validierungsverlust. Seeds 11/12 wiederholen die ausgewählte Einstellung.

Zunächst AutoNCP-CfC (30 Suchläufe + 10 Wiederholungen), danach LTC (ebenso 40):
insgesamt 80 Trainings und 30 finale Testauswertungen. Je Modell werden alle
fünf Zielpersonen-Einstellungen festgeschrieben, bevor dessen Testauswertungen
beginnen. Seed 10 wird aus dem gewählten Checkpoint ausgewertet, nicht erneut
trainiert. Frühere Pilotläufe werden nicht als Suchkandidaten wiederverwendet.

AutoNCP-CfC: 128 Neuronen, 64 Motor-Ausgänge, Sparsity-Level 0,2; feste
Verschaltung mit Seed 22222. Insgesamt 72.590 trainierbare Parameter,
davon 70.536 strukturell unmaskiert. LTC: 64 Zustandsdimensionen, vollständig
verbunden, sechs ODE-Unfolds, 59.914 trainierbare Parameter. Die alten
Architekturen bleiben erhalten; keine Anpassung an die Parameterzahl von
GRU98 oder dichtem CfC. LTC verwendet vollständige Gradienten mit
Activation-Checkpointing und begrenzt den ersten Null-Zeitschritt intern auf
mindestens 1e-6 s. Paket-MLP und Klassifikationskopf entsprechen dem bestehenden
Aufbau; derselbe Trainings-/Einfrierplan wird verwendet.

Bekannte Einschränkungen: explorative, bereits aus früheren Untersuchungen
bekannte Tests; veröffentlichte domänenweise Skalierung vor eigener Aufteilung;
gleiche Testaufnahmen über Seeds, überlappende Quelltrainingsmengen;
unterschiedliche Modellgrößen und Rechenzeiten trotz gleicher Suchbudgets.
Die LTC-Instabilität des früheren Piloten wird nicht durch Entfernen schwacher
Seeds ausgeblendet.

Fortschritt:

```bash
tail -f results/nfs_fi/normal_amplitude_liquid_five_targets/queue.log
```

`queue_status.json` nennt den aktuellen Job, abgeschlossene Trainings und das
Epochenprotokoll unter `jobs/*.log`. `summary.json` entsteht ab der ersten
Testauswertung. `protocol.json` enthält Einstellungen, Parameter-Audit und
Quelltext-/Split-Prüfsummen. `source_snapshot/` sichert die verwendeten Skripte.

Anfängliche Laufzeitschätzung 40–55 Stunden aus den bisherigen NCP-/LTC-Läufen,
abhängig von GPU-Auslastung; parallele Trainings können die Laufzeit verlängern.
Voraussetzung für parallele Starts: mindestens 2 GiB freier GPU-Speicher
vor dem nächsten Job; PyTorch-Speicherlimit 28 Prozent des GPU-Gesamtspeichers
(etwa 2,2 GiB). Batchgröße und Modell-/Trainingsparameter bleiben unverändert.
Die ursprüngliche, nur wartende Konfiguration ist unter `pre_concurrent_start/`
archiviert. Weiterhin sequenzielle Ausführung innerhalb dieser Warteschlange
und 1 GiB freie Festplattenreserve. Datei
`STOP_AFTER_CURRENT` in diesem Verzeichnis beendet nach dem aktuellen Job.
