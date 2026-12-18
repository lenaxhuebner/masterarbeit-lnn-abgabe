# Training mit zusätzlichem Paketverlust

Kurzer Pilot: Zielperson1, Seed10, GRU und CfC mit Mean Pooling, ohne16
Zeit-Embeddingkanäle. Beide Modelle werden vollständig neu trainiert,
50 Vortrainings- und200 Fine-Tuning-Epochen. Bisherige Ergebnisse bleiben erhalten.

Pro Trainingssequenz und Epoche wird gleichverteilt eine zusätzliche
Ausfallrate aus0/20/50/70Prozent gewählt. Das Muster ist mit gleicher
Wahrscheinlichkeit zufällige Indexlöschung oder ein zusammenhängender Block.
Erstes und letztes Paket bleiben erhalten. Es wird tatsächlich gelöscht,
nicht interpoliert; neue reale Abstände summieren übersprungene Intervalle.
Merkmale erhalten Padding -1, Deltas Padding0. Validierung und Test werden
im Training nicht augmentiert.

Augmentierung im Quell-Vortraining, Ziel-Anpassungstraining und Quell-Replay.
Pro Kombination aus Sample-ID, Phase, Epoche und Datenstrom deterministische
Masken, unabhängig vom Modell und globalen Zufallszustand. Bei jedem CfC-
Trainingsdurchgang werden die Hashes, Musterzahlen und behaltenen Paketanzahlen
mit dem entsprechenden GRU-Durchgang verglichen. Audit pro Epoche im History.

PT-Hyperparameter unverändert: GRU lr0,001/WeightDecay0,01; CfC
lr0,0001/WeightDecay0,001. FT: MLP lr0,003, zeitliche Zelle lr0,0009,
WeightDecay0,001, eingefrorene Projektion/Klassifikator, Replay600.
Splits exakt wie zuvor: Quelle4710/543, Ziel240/60/1057. Checkpoint-Auswahl
über minimale ungestörte Quell- bzw. Zielvalidierungsverluste.

Anschließend erneute Testauswertung bei0/20/50/70/90Prozent zusätzlichem
Verlust, zufällig und blockweise, mit Maskenseeds101/102/103. Die behaltenen
Indizes werden exakt gegen die gespeicherten Masken des vorherigen
Inferenzpiloten geprüft. Gegenübergestellt werden sauber und augmentiert
trainierte GRU/CfC sowie dieselben augmentierten CfC-Gewichte mit konstantem
direktem Zeitabstand. Keine zusätzliche Optimierung anhand der Testwerte.
Nullverlust-Vorhersagen müssen exakt den gespeicherten ausgewählten
FT-Checkpoints entsprechen.

```bash
cat results/nfs_fi/packet_loss_training_target1_seed10/queue_status.json
tail -f results/nfs_fi/packet_loss_training_target1_seed10/gru.log
tail -f results/nfs_fi/packet_loss_training_target1_seed10/cfc.log
```

Ergebnisse in `comparison.json`, je Modell Konfiguration, vollständige
Trainingshistorie und PT-/FT-Checkpoints. Testvorhersagen der Verlustbedingungen
unter `evaluation/`. `STOP_AFTER_CURRENT` verhindert den nächsten Queue-Schritt.
Kein weiterer Datendownload, serieller GPU-Betrieb, 40Prozent Allocatorlimit.

`preflight.json` protokolliert deterministische gepaarte Masken, alle acht
Muster-/Ratenkombinationen, korrekte Zeitaggregation, Erhalt der Labels,
Endpunkte und Padding sowie endliche Vorwärts-/Rückwärtsläufe beider Modelle.

Grenzen: ein Trainingsseed und eine Zielperson, explorativ bekannte Tests,
beibehaltene offizielle Normalisierung vor dem Split. Drei Ausfallmasken sind
keine Trainingswiederholungen. 90Prozent Verlust wird nicht trainiert und ist
eine Extrapolation im Test. Garantierte Endpunkte beschränken die Art der
simulierten Verluste. Unkorruptierte Validierung bevorzugt gute Leistung ohne
Zusatzverlust; es erfolgt hier keine Checkpointwahl anhand von Robustheitsmetriken.
