# Vollständige NFS-Fi-Tabelle mit gemeinsamen festen Trainingsparametern

Zehn Tabellenzeilen: normale Amplituden und Amplitudendifferenzen, jeweils
GRU64, dichter CfC mit echten bzw. konstanten Zeitabständen, AutoNCP-CfC und LTC.
Jede Zeile umfasst fünf Zielpersonen mit Seeds10/11/12, also15 Ergebnisse.
Insgesamt150 Ergebnisse. Gleiche gespeicherte Splits wie bisher.

Für alle Modelle, Eingaben und Personen gelten dieselben absoluten Lernraten:
PT0,0001; FT-Paket-MLP0,003; FT-rekurrenter Teil0,0009. PT-/FT-Weight-Decay
jeweils0,001. 50 PT-/200 FT-Epochen, AdamW, Mean-Pooling und bestehender Replay-
und Einfrierplan. Keine Hyperparametersuche. Validierungsbasierte PT-/FT-
Checkpointwahl, danach Testauswertung. GRU64 stattGRU98. Keine zusätzliche
Normalisierung, Zeit-Embeddings oder künstlichen Paketverluste.

Der vor Beginn neuer Auswertungen gespeicherte `plan.json` legt alle150 Jobs
und ihre Quellen fest:65 vollständige passende Resultate werden übernommen,
12 vorhandene Checkpoints nur auf dem Test ausgewertet,73 Trainings ergänzt.
Übernahme nur bei passenden vollständigen und gemeinsamen Initialgewichts-
Hashes, Split, Eingabe, Zeitmodus, Modellgröße, Architektur, Seeds und sämtlichen
Lernraten-/Weight-Decay-/Epochenparametern. Für Liquid-Modelle wird zusätzlich
die gespeicherte Zell-/Wiring-Konfiguration geprüft. Alte Läufe ohne vollständigen
Initialgewichts-Hash sind von der strengen Wiederverwendung ausgeschlossen.
Auswahl vorhandener gleichwertiger Quellen erfolgt nach Verfügbarkeit und
Pfad, nie nach Testkennzahlen. Originaldateien bleiben unverändert.

Quellen-Config- und Checkpoint-Hashes sowie Skript-/Split-Prüfsummen sind im
Plan dokumentiert. `source_snapshot/` sichert den Code. Bei neuen Trainings
dienen die Dateien in `initialization/` nur als untrainierte Initialgewichts-
Referenzen. Ergebnisse werden auf passende Test-IDs/Labels und auf aus den
Vorhersagen neu berechnete Accuracy und Macro-F1 geprüft.

Der Vergleich ist mit 150 von 150 Ergebnissen abgeschlossen.
[`summary.json`](summary.json) enthält die Einzelergebnisse.
Die [CSV-Tabelle](table.csv) und [LaTeX-Tabelle](results_table.tex) fassen
jeweils zuerst die drei Seeds pro Person zusammen und gewichten anschließend
die fünf Zielpersonen gleich. Die [Provenienz der Abbildung](nfsfi_model_comparison_provenance.json)
verknüpft die dargestellten Werte mit den Eingabedateien und ihren Prüfsummen.
Die Aufteilung der Jobs steht in `plan.json`, die Epochenverläufe in den
zugehörigen `job_*.log`-Dateien.

LTC- und AutoNCP-Architekturen bleiben gegenüber den früheren Versuchen
unverändert. Modelle sind nicht parameterangepasst. AutoNCP-Wiring bleibt
auf Seed22222 festgelegt. Echte Zeiten bleiben in nativen Sekunden;
Konstantzeit-CfC erhält den mittleren positiven Quelltrainingsabstand des
jeweiligen Splits. Erste Zeit-/Differenzwerte sind null; Differenzen werden
nicht durch Zeit geteilt; Padding wird ausgeschlossen.

Explorative bekannte Tests, gleiche Testaufnahmen über Seeds, überlappende
Quelltrainingsmengen und veröffentlichte Skalierung vor eigener Aufteilung
begrenzen die Schlussfolgerungen. Gleiche Trainingsparameter bedeuten weder
gleiches Rechenbudget noch individuell optimale Hyperparameter.
