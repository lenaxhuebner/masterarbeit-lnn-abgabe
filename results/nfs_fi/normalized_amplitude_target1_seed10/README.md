# Sequenznormierte Amplitude: kontrollierter GRU/CfC-Vergleich

Zielperson1, Seed10, drei neue Trainings: GRU sowie CfC mit echten und
konstanten direkten Zeitabständen. Mean Pooling, unveränderte feste Splits,
50 Vortrainings-/200 Fine-Tuning-Epochen. Keine Paketverlustaugmentation.

## Eingabe und Normierung

Nur117 Amplitudenmerkmale aus den offiziellen Spalten19:136 (nullbasiert),
keine RSSI-, Phasen- oder Zeit-Embeddingmerkmale. Je Sample und Subcarrier
über ausschließlich gültige Pakete: eigenen Mittelwert abziehen und durch
die eigene Populationsstandardabweichung dividieren. Bei SD<=1e-8 wird der
Kanal auf null gesetzt. Padding wird nicht einbezogen und anschließend -1.

Die Aktivitätslabels gehen nicht in die Transformation ein. Keine Statistik
wird von anderen Samples übernommen; Test-/Validierungssequenzen verwenden
nur ihre eigenen Eingabewerte. Das ist eine Offline-Normierung kompletter
Fenster und keine kausale Online-Verarbeitung vor Abschluss eines Fensters.

Die normierten Verläufe behalten Form und Reihenfolge, Subcarrier-Beziehungen,
Sequenzlänge und native Zeitstempel. Mittelwert/Skalierung als einfache
Amplitudenmerkmale verschwinden. Kanäle ohne Variation bleiben unterscheidbar.
Echte Zeitinformationen müssen dadurch nicht zwangsläufig nützlich werden.

Eingabe-MLP117->128->64; Hidden State64; CfC-Backbone128. Originalprojektion
und Klassifikator bleiben erhalten. GRU51.786, CfC76.362 Parameter.
Gemeinsame initiale MLP-/Kopfgewichte werden zwischen Modellen hashgeprüft.
Die erste MLP-Schicht ist kleiner als beim bisherigen370-Merkmal-Modell.

## Zeit- und Trainingsprotokoll

- GRU erhält keine expliziten Zeitmerkmale und ignoriert separate Deltas.
- CfC real erhält die ursprünglichen Abstände in Sekunden.
- CfC konstant erhält den Mittelwert positiver Quelltrainingsintervalle;
  erster und gepaddeter Abstand bleiben null. Alle Amplitudeneingaben und
  Initialgewichte sind identisch zu CfC real.

PT-Hyperparameter wie zuvor: GRU lr0,001/WeightDecay0,01; CfC
lr0,0001/WeightDecay0,001. FT MLP lr0,003, zeitliche Zelle lr0,0009,
WeightDecay0,001, Replay600; Projektion/Klassifikator eingefroren.
Quelltrain4710/Quellval543, Zieltrain240/Zielval60/Zieltest1057.
Vortrainings-/FT-Checkpoint nach minimalem jeweiligem Validierungsverlust;
keine Testschwelle oder vorzeitiger Abbruch. Zieltest nach FT-Auswahl.

## Ausführung

```bash
cat results/nfs_fi/normalized_amplitude_target1_seed10/queue_status.json
tail -f results/nfs_fi/normalized_amplitude_target1_seed10/gru.log
tail -f results/nfs_fi/normalized_amplitude_target1_seed10/cfc_real.log
tail -f results/nfs_fi/normalized_amplitude_target1_seed10/cfc_constant.log
```

Queue: `scripts/queue_nfsfi_normalized_amplitude.py`. Ergebnisse in
`comparison.json`, pro Modell Konfiguration, `feature_control.json`, History,
Vorhersagen und Checkpoints. `STOP_AFTER_CURRENT` verhindert weitere Starts.
Keine bestehenden Resultate überschrieben und keine weiteren Downloads.

`preflight.json`: Nullmittelwert/Einheits-SD, konstante und einzelne Pakete,
Paddingausschluss, Labelunabhängigkeit, Ausschluss anderer Merkmale,
Invarianz gegenüber positiver affiner Skalierung (bis Rundung), unveränderte
Zeiten, endliche Forward-/Backward-Pfade und gemeinsame Initialgewichte.
Die Transformation protokolliert außerdem für den echten Datensatz maximale
Mean-/SD-Abweichungen und Zahl der auf null gesetzten konstanten Kanäle.

Grenzen: eine Zielperson/ein Seed, explorativ bekannter Test, offizielle
Vorverarbeitung beibehalten. Bisherige370-Merkmal-Modelle sind kein passend
kontrollierter unnormierter Amplitudenvergleich: Merkmalsumfang und erste
Schicht ändern sich ebenfalls. Dieser Pilot prüft insbesondere echte gegenüber
konstanter Zellzeit innerhalb derselben normierten Amplitudenaufgabe.
