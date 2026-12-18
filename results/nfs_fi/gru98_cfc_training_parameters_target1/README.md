# GRU98 mit CfC-Trainingsparametern

Drei Läufe (Seeds 10, 11, 12) für Zielperson 1 mit Amplitudendifferenzen,
118 Eingängen einschließlich Nullkanal und Mean-Pooling. GRU98 mit 76.258
Parametern. Keine zusätzliche Normalisierung, Zeit-Embeddings oder künstlichen
Paketverluste; separate Zeitabstände werden von der GRU nicht verwendet.

Gegenüber `parameter_matched_gru_differences/target_01` werden ausschließlich
die beiden Vortrainingsparameter geändert: Lernrate 0,001 -> 0,0001 und
Weight Decay 0,01 -> 0,001. Damit entsprechen sie den festen CfC-Parametern.
Anpassung unverändert: Paket-MLP-Lernrate 0,003, rekurrente Lernrate 0,0009,
Weight Decay 0,001. 50 Vortrainings- und 200 Anpassungsepochen, AdamW,
identischer Split und Replay. Keine neue Hyperparametersuche.

Vor Start wurden die vollständigen Initialgewichte je Seed gegen die
bisherigen GRU98-Läufe geprüft. Nach jedem Lauf werden Initialisierungs-,
Split- und Merkmalsmetadaten sowie IDs und Labels der Testaufnahmen abgeglichen.
Checkpointwahl nach Source-/Target-Validierungsverlust; Testauswertung erst
nach Abschluss des Trainings. Bekannte explorative Tests; drei Seeds teilen
dieselben Testaufnahmen. Da Lernrate und Weight Decay gemeinsam geändert
werden, isoliert der Versuch nicht deren jeweiligen Einzelbeitrag.

`summary.json` enthält neue und frühere Ergebnisse sowie gepaarte Änderungen,
Mittelwerte und Stichprobenstandardabweichungen. `protocol.json` enthält
Einstellungen und Prüfsummen; `source_snapshot/` sichert die verwendeten Skripte.

```bash
tail -f results/nfs_fi/gru98_cfc_training_parameters_target1/queue.log
```

Die Epochenprotokolle stehen in `seed_10.log`, `seed_11.log`, `seed_12.log`.
Sequenzielle Ausführung, mindestens 2 GiB freier GPU-Speicher vor jedem Job,
28 Prozent PyTorch-Speicherlimit und 1 GiB Plattenreserve. Datei
`STOP_AFTER_CURRENT` stoppt zwischen Jobs.

Beim ersten Start meldete NVML einen Treiber-/Bibliotheksversionskonflikt,
bevor ein Training begonnen hatte. CUDA-Verfügbarkeit, Speicherabfrage und
eine Matrixmultiplikation wurden danach erfolgreich geprüft. Die Queue
verwendet bei fehlschlagendem `nvidia-smi` eine CUDA-Speicherabfrage in einem
kurzlebigen Hilfsprozess. Die ursprüngliche Fehlermeldung und Konfiguration
liegen unter `initial_nvml_start_failure/`; keine Änderung der Hyperparameter.
