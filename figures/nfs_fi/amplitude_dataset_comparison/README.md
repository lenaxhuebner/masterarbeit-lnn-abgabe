# Vergleich der Amplituden zwischen Datensätzen

- [Beispiele der Aktivität Gehen](walking_amplitudes.pdf): je Zeile ein Validierungsfenster; links bestehende Skala, rechts dieselben Werte nach kanalweisem Z-Score. Drei ohne Modellergebnisse ausgewählte Kanäle je Datensatz. Innerhalb einer Zeile identische Pakete; zwischen Zeilen unterschiedliche Hardware, Kanäle und Fensterdauern.
- [Abtastung und zeitliche Struktur](sampling_and_dynamics.pdf): Verteilungen von Paketabstand, Fensterdauer und Lag-1-Korrelation der Amplitude bzw. ihrer Differenzen.
- [Information in einfachen Statistiken](static_amplitude_information.pdf): fester ExtraTrees-Klassifikator auf Trainings-/Validierungsdaten, keine rekurrente Verarbeitung. Keine direkte Gleichsetzung der unterschiedlichen Aufgaben/Splits.

Detaillierte Ergebnisse und Grenzen: [Ergebnisbericht](../../../results/nfs_fi/amplitude_dataset_comparison/README.md). NFS-Fi-Zeit-/Verlaufsplots nutzen Zielperson1 (60 Validierungsaufnahmen), EHUNAM den Fold mit Testperson f (nur Training/Validierung), WISDOM die50x50-Pipeline, GJWiFi E1 den Fold mit Testperson01 (nur Training/Validierung).

Absolute Amplitudenhöhen sind wegen unterschiedlicher Vorverarbeitung und Messsysteme nicht direkt vergleichbar. Normierung rechts ist nur eine Darstellung. Keine neuen neuronalen Trainings oder Testauswertungen. Alle PDFs16 cm breit, Computer Modern Roman12 pt.
