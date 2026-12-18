# GRU64: Amplitudendifferenzen mit CfC-Trainingsparametern

Zielperson 1, Seeds 10/11/12, GRU64 mit 51.914 Parametern. Eingabe:
117 Differenzen aufeinanderfolgender Amplituden plus Nullkanal wie im
bisherigen Differenzvergleich. Erster Differenzvektor null, keine Division
durch den Zeitabstand, kein zusätzlicher Z-Score oder Zeit-Embedding.
Mean-Pooling; keine künstlichen Paketverluste. Separate Zeitabstände werden
von der GRU nicht verwendet.

Vortraining: Lernrate 0,0001 und Weight Decay 0,001 statt bisher 0,001 und
0,01. Anpassung unverändert: Paket-MLP 0,003, GRU 0,0009, Weight Decay 0,001.
Je 50 Vortrainings- und 200 Anpassungsepochen, AdamW, gleiche Splits, Replay
und validierungsbasierte Checkpointwahl; anschließend Testauswertung.
Keine Hyperparametersuche. Der Test ergänzt die entsprechende GRU98-Kontrolle
mit Differenzen sowie die GRU64-/GRU98-Kontrollen mit normalen Amplituden.

Referenzen sind die früheren GRU64-Differenzläufe in
`amplitude_differences_target1_seed10/gru_no_time` und
`amplitude_difference_confirmation_target1/seed_*/gru_no_time`.
Alle vollständigen Initialgewichte werden geprüft. Beim älteren Seed10 wurde
noch kein vollständiger Initialisierungs-Hash gespeichert: Er wird deshalb
aus dessen eingefrorenem Runner rekonstruiert; der damals gespeicherte Hash
der gemeinsamen Anfangsgewichte wird zusätzlich abgeglichen. Eine vorherige
Vorbereitungsfehlermeldung hierzu liegt in
`legacy_metadata_preparation_failure.json`; dabei hatte kein Training begonnen.
Die Originalergebnisse bleiben unverändert.

`summary.json` enthält alte und neue Ergebnisse sowie gepaarte Änderungen,
Mittelwerte und Stichprobenstandardabweichungen. Nur eine Zielperson;
bekannte explorative Tests, gleiche Testaufnahmen über Seeds; Lernrate und
Weight Decay werden gemeinsam geändert und nicht einzeln isoliert.

```bash
tail -f results/nfs_fi/gru64_difference_cfc_parameters_target1/queue.log
```

Epochenprotokolle: `seed_10.log`, `seed_11.log`, `seed_12.log`.
Konfiguration/Prüfsummen: `protocol.json`; Skripte: `source_snapshot/`.
Speichercheck mit CUDA-Fallback bei NVML-Problemen, mindestens 2 GiB frei,
28 Prozent PyTorch-Speicherlimit und 1 GiB Plattenreserve.
Anfängliche Laufzeitschätzung etwa 3–5 Minuten, abhängig von GPU-Auslastung.
