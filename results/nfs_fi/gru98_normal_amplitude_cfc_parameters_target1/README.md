# GRU98: normale Amplituden mit festen CfC-Trainingsparametern

Zielperson 1, Seeds 10/11/12, normale veröffentlichte Amplituden mit 117
Merkmalen. Keine zusätzliche Normalisierung, Differenzen, Nullkanäle,
Zeit-Embeddings oder künstlichen Paketverluste. GRU98 mit 76.130 Parametern,
Paket-MLP117->128->64, maskiertes Mean-Pooling, Projektion98->32->32->10.
Die GRU verwendet keine separaten Paketzeitabstände.

Fest vorgegebene CfC-Trainingsparameter: PT-Lernrate 0,0001 und PT-Weight-Decay
0,001; FT-Paket-MLP-Lernrate 0,003, FT-rekurrente Lernrate 0,0009,
FT-Weight-Decay 0,001. Je 50 PT- und 200 FT-Epochen, AdamW,
identische Splits und Replay. Keine neue Hyperparametersuche.
Checkpointwahl nach Source-/Target-Validierungsverlust, danach Testauswertung.

Referenz: GRU98 aus `normal_amplitude_five_targets/target_01` mit Faktor1
und PT-Weight-Decay0,01 (PT-Lernrate0,001). Für alle drei Seeds wurden
die vollständigen Initialgewichte auf Übereinstimmung geprüft.
`summary.json` enthält neue und bisherige GRU98-Ergebnisse sowie gepaarte
Änderungen. Die früheren Ergebnisse stammen aus der personenspezifischen
Suche; dies bleibt eine explorative Kontrolle auf bekannten Tests.

Passender CfC-Vergleich: bestehende feste Faktor-1-Läufe unter
`amplitude_overnight/raw_amplitude_control/target_01/seed_*/cfc_real`.
Trainingsparameter, Eingabe und Split wurden vor Start auf Übereinstimmung
geprüft. Für einen Vergleich mit der ursprünglichen Modellgröße sind dort
auch GRU64-Ergebnisse vorhanden; deren PT-Einstellungen unterscheiden sich.

Das Experiment prüft, ob die geänderten Vortrainingsparameter auch bei normalen
Amplituden helfen. Die Größe bleibt GRU98. Lernrate und Weight Decay werden
gemeinsam geändert; ihre Einzelbeiträge sind damit nicht isoliert.
Nur eine Zielperson; Seeds teilen denselben Test. Die veröffentlichte
domänenweise Amplitudenskalierung vor eigener Aufteilung bleibt erhalten.

```bash
tail -f results/nfs_fi/gru98_normal_amplitude_cfc_parameters_target1/queue.log
```

Epochen: `seed_10.log`, `seed_11.log`, `seed_12.log`.
`protocol.json` enthält Konfiguration und Quelltext-/Split-/Referenz-Prüfsummen;
`source_snapshot/` sichert die Skripte. Nach Abschluss drei Ergebnisse mit
Mittelwert und Stichprobenstandardabweichung in `summary.json`.
Speichercheck mit CUDA-Fallback bei NVML-Problemen, mindestens 2 GiB frei,
28 Prozent PyTorch-Speicherlimit und 1 GiB Plattenreserve.
Anfängliche Laufzeitschätzung: etwa 3–5 Minuten, abhängig von GPU-Auslastung.
