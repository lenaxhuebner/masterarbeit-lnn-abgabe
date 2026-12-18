# NFS-Fi-Ergebnisabbildungen

Erzeugung: `data/processed/wimans/env/bin/python scripts/plot_nfsfi_results.py`.
Alle Dateien sind eigenständige PDFs,16cm breit, Computer Modern Roman12pt.
Keine PNGs. Numerische Plotdaten, Interpretationsumfang und SHA256 der
zugrunde liegenden JSON-Dateien: `results/nfs_fi/plots/manifest.json`.

## Personenvergleich

`model_comparison_subjects.pdf`: Accuracy und Macro-F1 der Mean-Pooling-Modelle
mit echtem Zeit-Embedding nach Anpassung an die jeweilige Zielperson. Punkte:
Mittelwert über Seeds10/11/12; Fehlerbalken: Stichproben-SD dieser drei Seeds.
Fünf getrennte Zielpersonen. Ziel4 hat kleinere Anpassungs-/Validierungsmengen
und sehr kleine Klassen, bleibt aber vollständig enthalten. Verbindung zu
gemittelten Gesamtzahlen siehe ursprüngliches Overnight-Summary.

## Vortraining und Readout

`cfc_hyperparameters.pdf`: Quellvalidierungsaccuracy der nach minimalem
Quellvalidierungsverlust gewählten CfC-Vortrainingscheckpoints. Seed10,
50Epochen, letzter Zustand. Standardwerte WeightDecay0,01, Backbone128.
Die unteren Regularisierungsvarianten verwenden lr0,0001; die Zeitvarianten
lr0,0003. Das grüne Ergebnis entspricht WD0,001/lr0,0001.

`readout_comparison.pdf`: Quellvalidierung nach Vortraining und Zieltest nach
Fine-Tuning für letzten Zustand, Mean Pooling und erweiterten EHUNAM-Readout.
Zielperson1, Seed10, keine Seed-Streuung. Modellabhängige gewählte PT-
Hyperparameter bleiben innerhalb einer Architektur gleich. Der EHUNAM-Readout
ergänzt6.209 Parameter; der Unterschied ist nicht allein einer einzelnen
Statistik zuzuschreiben.

## Zeitkontrollen

`time_controls_target1.pdf`: sechs vollständig dreifach durchgeführte
Bedingungen der Zielperson1. Punkte/Fehlerbalken sind Mittelwert/Seed-SD.
Entferntes Embedding bedeutet16 konstante Nullkanäle; konstantes Embedding
bedeutet Sinus-/Kosinuswerte eines festen Intervalls. CfC-Zellzeiten werden
unabhängig davon kontrolliert. Die Konstante stammt allein aus Quelltraining.

`time_controls_pilot.pdf`: alle drei Bedingungen ohne Embedding für Personen
1–3, ausschließlich Seed10. Keine Fehlerbalken. Linien verbinden verschiedene
Zielpersonen zur visuellen Zuordnung, zeigen aber keinen zeitlichen Verlauf.

## Paketverluste

`packet_loss_inference.pdf`: sauber trainierte eingefrorene Modelle,
Trainingsseed10, Personen1–3. Je Ausfallbedingung Mittel über drei identische
Masken pro Person, anschließend gleich gewichtetes Personenmittel. CfC mit
konstanter Inferenzzeit verwendet dieselben Gewichte wie der CfC mit echter
Zeit; der konstant trainierte CfC ist ein eigener Trainingslauf. Kein Embedding.

`packet_loss_training.pdf`: sauber gegenüber mit Verlustaugmentierung
trainierter GRU/CfC. Ausschließlich Zielperson1, Seed10. Kurven mitteln die
drei ursprünglichen Ausfallmasken101/102/103. Training mit zufälligen Raten
0/20/50/70Prozent und gleichwahrscheinlichen Zufalls-/Blockmustern. Auswahl
der Checkpoints über ungestörte Validierungsverluste.90Prozent ist Extrapolation.

`augmentation_time_effect.pdf`: gepaarte Accuracy-Differenz echter minus
konstanter direkter Zeit am identischen augmentierten CfC. Positive Werte
bedeuten einen Vorteil echter Zeit. Fehlerbalken sind SD über drei
Ausfallmasken, ausdrücklich keine Trainingsseed-Streuung und keine
Konfidenzintervalle. Der Nullverlustpunkt ist eine einzelne Auswertung.

In allen Verlustdiagrammen bezeichnet die x-Achse die angeforderte zusätzliche
Ausfallrate. Erstes und letztes Paket bleiben erhalten, daher kann die
tatsächliche Rate bei sehr kurzen Sequenzen geringer sein. Pakete werden
gelöscht, nicht interpoliert. Echte Zeitabstände werden nach Löschung
aufsummiert. Keine Darstellung als natürliche Paketverlustrate.

## Grenzen

Explorative bereits betrachtete Testdaten, beibehaltene offizielle
Domain-Normalisierung vor dem Split, begrenzte Personen-/Umgebungsvielfalt
und unterschiedliche Hyperparameter-Suchbudgets. Abbildungen mit einem
Seed erlauben keine Aussage über Trainingsstabilität. Fehlerbalken dürfen
wegen unterschiedlicher Wiederholungseinheiten nicht zwischen Diagrammen
gleich interpretiert werden. Unterschiedliche Panels stellen teils andere
Zielpersonen/Referenzmodelle dar; deren absolute Niveaus sind zu beachten.

## Vergleich mit anderen Datensätzen

Die neue [Amplitudendiagnose](../amplitude_dataset_comparison/README.md) vergleicht NFS-Fi mit EHUNAM, WISDOM und GJWiFi anhand bestehender Trainings-/Validierungsdaten: Gehbeispiele, Abtastung, Lag-Korrelationen und einfache Statistik-Klassifikatoren. [Ergebnisbericht](../../../results/nfs_fi/amplitude_dataset_comparison/README.md). Keine neuen neuronalen Trainings oder Testauswertungen; unterschiedliche Aufgaben und Vorverarbeitungen beachten.

## Konsolidierte Amplitudenexperimente und Fehleranalyse

[Gesamtbericht](../../../results/nfs_fi/amplitude_results_summary/README.md), [Ergebnistabelle](../../../results/nfs_fi/amplitude_results_summary/experiment_overview.csv), [Fehleranalyse-PDFs](../amplitude_results_summary/README.md). Hauptvergleich über fünf Personen und drei Seeds; zusätzliche Kontrollen für Zielperson1 separat ausgewiesen. Keine neuen Trainingsläufe.
