# GRU64 mit normalen Amplituden und CfC-Trainingsparametern

Zielperson 1, drei Seeds (10/11/12), 117 veröffentlichte Amplitudenmerkmale.
GRU64 mit 51.786 Gesamtparametern, Mean-Pooling, keine zusätzliche
Normalisierung, Differenzen, Zeit-Embeddings oder Verlustaugmentation.
Identische Splits und Training wie beim aktuellen GRU98-Amplitudentest.

Festgelegte Lernraten: PT 0,0001; FT-Paket-MLP 0,003; FT-GRU 0,0009.
Weight Decay jeweils 0,001. 50 PT-/200 FT-Epochen, AdamW, Replay und
validierungsbasierte Checkpointwahl. Keine Hyperparametersuche.

Initialgewichte gegen frühere GRU64-Läufe geprüft; diese dienen der gepaarten
Referenz in `summary.json`. Nur PT-Lernrate und PT-Weight-Decay unterscheiden
sich von den alten GRU64-Läufen. Der gleich parametrisierte GRU98-Vergleich
liegt in `gru98_normal_amplitude_cfc_parameters_target1`, die passenden CfC-
Ergebnisse in `amplitude_overnight/raw_amplitude_control/target_01`.
Unterschiedliche Modellgrößen; bekannte explorative Tests und nur eine Person.

```bash
tail -f results/nfs_fi/gru64_normal_amplitude_cfc_parameters_target1/queue.log
```

Epochen in `seed_10.log`, `seed_11.log`, `seed_12.log`; Kennzahlen und gepaarte
Änderungen in `summary.json`. `protocol.json` und `source_snapshot/` dokumentieren
Konfiguration und Quelltext. Speichercheck mit CUDA-Fallback bei NVML-Problemen.
Anfängliche Laufzeitschätzung etwa 3–5 Minuten, abhängig von GPU-Auslastung.
