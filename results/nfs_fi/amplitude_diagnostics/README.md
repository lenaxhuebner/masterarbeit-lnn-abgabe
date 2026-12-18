# Amplitude: Visualisierung und statische Validierungsproben

Übertragung der Darstellungen aus
`scripts/compare_wisdom_gjwifi_time_amplitude.py`: Amplitudenzeitreihen und
Klassenprofile aus Mittelwert/Standardabweichung, ergänzt um denselben fest
eingestellten ExtraTrees-Klassifikator (128 Bäume, min_leaf2, sqrt,
class_weight balanced, seed42; hier n_jobs2).

## Daten und Darstellung

Es werden die offiziellen Eingabespalten19:136 (nullbasiert,117 Merkmale)
verwendet: domainweise min-max-normalisierte Amplitude des konjugierten
Produkts zweier CSI-Ströme. Das sind weder unveränderte Einzelantennen-
Amplituden noch physikalisch zwischen WISDOM/GJWiFi/NFS-Fi vergleichbare Werte.
Die Verarbeitung ist in der geprüften offiziellen MATLAB-Funktion
`func_form_train_test_dataset.m` dokumentiert.

Keine Testsequenzen für Diagramme oder Proben. Sichtbare Aufteilung:
Quelltrain4710/Quellval543 und Zieltrain240/Zielval60 für Zielperson1.
Originaldaten werden hash- und zeitgeprüft geladen, jedoch für diese
Auswertung ausschließlich die Train-/Validierungs-IDs verwendet.

Die zusätzliche Plot-Skalierung (Mittelwert und SD über Pakete) wird allein
aus dem Quelltraining bestimmt. Drei dargestellte Kanäle werden nach
standardisierter zeitlicher Varianz im Quelltraining ausgewählt. Pro Klasse
wird aus den sechs Zielvalidierungssequenzen ein Beispiel nahe der medianen
Dauer und Varianz deterministisch gewählt. Zeitreihen sind zusätzlich je
Sequenz zentriert, zeigen also Form und Dynamik statt des Pegeloffsets.
Originale unregelmäßige Zeitachse, keine Glättung oder Interpolation.

Klassenprofile: je Subcarrier der Median der Sequenzmittelwerte bzw. der
zeitlichen Sequenzstandardabweichungen innerhalb einer Validierungsklasse.
Die Profilplots sind nicht je Sequenz zentriert und bewahren Pegelunterschiede.
Farbskalen in Einheiten der Quelltrainings-SD. Keine festen abgeschnittenen
Farbwerte. Alle drei Abbildungen als separate PDF,16cm breit,
Computer Modern Roman12pt. Keine PNG-Ausgaben.

- `figures/nfs_fi/amplitude_diagnostics/activity_amplitude_examples.pdf`
- `figures/nfs_fi/amplitude_diagnostics/source_val_class_amplitude_profiles.pdf`
- `figures/nfs_fi/amplitude_diagnostics/target_val_class_amplitude_profiles.pdf`

## Explorative Amplitudenproben (Accuracy)

| Merkmale | Quelltrain -> Quellval | Quelltrain -> Zielval | Zieltrain -> Zielval |
|---|---:|---:|---:|
| Mittelwert |95,58%|18,33%|91,67%|
| Standardabweichung |87,29%|11,67%|85,00%|
| Mittelwert+Standardabweichung |95,40%|5,00%|91,67%|

Die Modelle verwenden nur117 Amplitudenmittelwerte,117 Standardabweichungen
oder deren Verkettung. Keine Paket-Reihenfolge, Zeitabstände, Anzahl,
RSSI oder Phasenmerkmale. Eine zeitliche Streuungsstatistik enthält zwar
Information über die Variation innerhalb einer Sequenz, jedoch nicht die
Reihenfolge der Einzelpakete. Keine Hyperparameteroptimierung.

Klassen sind innerhalb bekannter Personen bereits durch statische
Amplitudenstatistiken gut unterscheidbar. Der unveränderte Transfer auf
Zielperson1 fällt bei diesen Proben stark ab. Das ist ein Hinweis auf
personenabhängige Amplitudenprofile, kein Beweis genereller Nichtübertragbarkeit
oder dafür, dass zeitliche Modelle grundsätzlich überflüssig sind.

Grenzen: explorative mehrfach genutzte Validierung, kleine Zielvalidierung
mit60 Sequenzen, beibehaltene offizielle Domain-Normalisierung vor dem Split.
Keine unabhängigen Testwerte und keine direkte Rangfolge gegenüber neuronalen
Modellen mit anderen Features/Auswahlverfahren. `report.json` enthält
Provenienz, Auswahlregeln und Kennzahlen; `validation_probes.csv` die Proben.

Ausführen:
`data/processed/wimans/env/bin/python scripts/visualize_nfsfi_amplitude.py`
