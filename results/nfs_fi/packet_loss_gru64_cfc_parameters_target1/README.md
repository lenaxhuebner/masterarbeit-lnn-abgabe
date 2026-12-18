# Paketverlust: GRU64 mit CfC-Trainingsparametern

Reine Testauswertung der sauber trainierten GRU64-Modelle für Zielperson 1,
je drei Seeds und zwei Eingaben: normale Amplituden und Amplitudendifferenzen.
PT-Lernrate 0,0001 und Weight Decay 0,001; FT 0,003/0,0009, Weight Decay0,001.
Kein neues Training oder erneute Checkpointwahl.

Zusätzliche blockweise Paketverluste von 0/30/50/70 Prozent. Bei positiven
Stufen je drei Masken (Seeds101/102/103), gepaart über Modelle und Trainings-
Seeds. Erster und letzter Paketindex bleiben erhalten. Die Masken entsprechen
exakt `packet_loss_amplitude_difference_target1`: gespeicherte Indexarrays,
Offsets und IDs werden verglichen, danach zusätzlich Masken-Hashes geprüft.
Amplitudendifferenzen werden erst nach Entfernung der Pakete neu berechnet;
keine Interpolation. Realzeitlücken werden akkumuliert. GRU nutzt keine
expliziten Zeitabstände. Konstantzeit-CfC verwendet weiterhin seinen festen
Schritt pro erhaltenem Paket.

Bei 0 Prozent müssen alle GRU-Vorhersagen mit den gespeicherten sauberen
Testergebnissen übereinstimmen. 60 neue Kennzahlenzeilen, zugehörige Vorhersagen
und Masken werden gespeichert. Erst Masken pro Seed mitteln, danach drei
Trainings-Seeds gleich gewichten. Nur eine Zielperson und bekannte Tests;
synthetische Verluste sind keine Messung der natürlichen Paketverlustrate.

Die bisherigen CfC-echt-/CfC-konstant-Ergebnisse werden unverändert aus der
vorherigen Auswertung übernommen. Die neu trainierte GRU64 ersetzt dabei
nur die alte GRU-Spalte. `combined_summary.json` dokumentiert beide Quellen,
`comparison.csv` enthält Accuracy und Macro-F1 für alle Tabellenbedingungen.
`summary.json` enthält ausschließlich die neue GRU-Auswertung.
`provenance.json` und `source_snapshot/` dokumentieren Quelltext und Prüfsummen.

```bash
tail -f results/nfs_fi/packet_loss_gru64_cfc_parameters_target1/evaluation.log
```
