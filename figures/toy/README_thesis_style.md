# LaTeX-Formatierung der ausgewählten Toy-Abbildungen

## Modellvergleich mit Parameterbudget

`frequency/results/model_comparison_frequency_irregularity_sweep.pdf` verwendet
15 × 11,3 cm und Computer Modern Roman in 12 pt. Accuracy und Macro-F1 stehen
oben nebeneinander, die Abtastungseigenschaften mit zwei y-Achsen darunter.
Der Gesamttitel entfällt; der freie obere Rand ist entsprechend reduziert.
Linien sind 0,65 pt dünn, Mittelwertmarker 3 pt groß und Seed-Punkte verkleinert.
Die Modellegende ist gemeinsam; die beiden Abtastungskurven sind über die
farbigen y-Achsen bezeichnet. Regeneration ohne CSV oder PNG:
Im unteren Diagramm sind Paketanzahl und linke Achse blau (#0072B2), der
Variationskoeffizient und die rechte Achse orange (#D55E00).
`python -m src.analysis.plot_frequency_irregularity_sweep`.

Auch `frequency/results/model_comparison_sine_frequency_strong_irregular.pdf`
verwendet das nachfolgend beschriebene Modellvergleichslayout (15 × 8,5 cm,
12 pt). Regeneration mit dem Result-Set-Namen `sine_frequency_strong_irregular`.
Dies gilt ebenfalls für `frequency/results/model_comparison_sine_frequency_extreme_irregular.pdf`,
mit dem Result-Set-Namen `sine_frequency_extreme_irregular`.
Die beiden Modellvergleiche `time_critical/results/strict/model_comparison_time_critical.pdf`
und `time_critical/results/weak_signal_cues/model_comparison_time_critical_weak_signal_cues.pdf`
nutzen ebenfalls 15 × 8,5 cm und 12 pt. Ihre Gesamttitel sind für diese Breite
gekürzt. Regeneration über `src.analysis.plot_model_comparison` mit den
Result-Set-Namen `time_critical_strict` und `time_critical_weak_signal_cues`.

`fixed_duration_3s/results/model_comparisons/irregular/variable_noise0p3/model_comparison_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf`
verwendet 15 × 8,5 cm, Computer Modern Roman und 12 pt. Die beiden Kennzahlen
stehen nebeneinander; die Modellnamen sind horizontal gesetzt, CfC-AutoNCP
zweizeilig. Seed-Marker sind verkleinert. Ergebnisse und Farben bleiben erhalten.
Dieselbe Formatierung gilt für
`fixed_duration_3s/results/model_comparisons/regular/variable_noise0p3/model_comparison_regular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf`.
Zum Regenerieren im folgenden Befehl `irregular_3s` durch `regular_3s` ersetzen.
Auch `model_comparison_strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf`
unter `fixed_duration_3s/results/model_comparisons/strong_irregular/variable_noise0p3/`
nutzt dieses Layout; der entsprechende Result-Set-Name beginnt mit `strong_irregular_3s`.
Regeneration ohne CSV- oder PNG-Ausgaben:

```bash
MPLCONFIGDIR=/tmp/toy-thesis-matplotlib .venv/bin/python -m src.analysis.plot_model_comparison irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs
```

## Datensatzabbildungen

`fixed_duration_3s/results/distribution_shift/irregular_to_strong_irregular_3s_variable_noise0p3/generalization_irregular_to_strong.pdf`
verwendet 15 × 8,3 cm, Computer Modern Roman in 12 pt und eine gemeinsame
Legende unter beiden Kennzahlen. Die Seed-Marker sind verkleinert. Zur
Regeneration nur `save_comparison_plot` aus `src.analysis.evaluate_distribution_shift`
mit der vorhandenen `distribution_shift_summary.json` aufrufen; eine erneute
Modellauswertung ist für die Formatierung nicht erforderlich.
Dieselbe Formatierung gilt für `generalization_strong_to_irregular.pdf` unter
`fixed_duration_3s/results/distribution_shift/strong_irregular_to_irregular_3s_variable_noise0p3/`.
Die Legende berücksichtigt dort die umgekehrte Trainings-/Testrichtung.
Beide Generalisierungsabbildungen haben keinen Gesamttitel; die Diagrammtitel
Accuracy und Macro-F1 bleiben erhalten.
Der dadurch freie obere Rand ist um 1,2 cm reduziert; die physischen Plotgrößen
bleiben unverändert.

Der Loss-Vergleich
`loss_curves_strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs.pdf`
im Verzeichnis `fixed_duration_3s/results/model_comparisons/strong_irregular/variable_noise0p3/`
nutzt 15 × 10,5 cm, Computer Modern Roman in 12 pt, 0,65-pt-Linien und eine
gemeinsame Legende. Die vier Modelle bleiben im 2×2-Raster, Daten und Seed 1
bleiben erhalten. Regeneration ohne CSV-/PNG-Ausgaben:

```bash
MPLCONFIGDIR=/tmp/toy-thesis-matplotlib .venv/bin/python -m src.analysis.plot_training_curves strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs --loss-only
```

Die folgenden Datensatz-PDFs haben exakt15cm Seitenbreite. Text und Achsenticks
verwenden Computer Modern Roman in12pt; mathematische Beschriftungen nutzen
die zugehörigen Computer-Modern-Schriften. Alle Schriften sind eingebettet.
Kein bbox_inches=tight: Die Breite bleibt beim Speichern unverändert.

- fixed_duration_3s/toy_dataset_irregular_3s_variable_noise0p3.pdf:15x14cm,
  ohne Gesamttitel; deutsche Aktivitätsnamen: Stehen, Langsames Gehen,
  Schnelles Gehen, Laufen, Treppe hinaufgehen und Treppe hinuntergehen.
  Klassennummern und Teilgrafiken bleiben erhalten.
- fixed_duration_3s/toy_dataset_irregular_3s_variable_noise0p3_3x2.pdf:
  zusätzliche Variante mit drei Aktivitäten je Zeile und zwei Zeilen,
  15x10,5cm, ohne Gesamttitel. Dieselben Samples, Kanäle und Achsengrenzen
  wie in der ursprünglichen Variante; diese bleibt erhalten.
- fixed_duration_3s/toy_dataset_irregularity_comparison_3s.pdf:15x12,5cm,
  breitere Sinus-Signalachse bei ursprünglicher kompakter Höhe;
  reguläre Abtastung als durchgezogene Linie. Kein Gesamttitel;
  Teilüberschriften und Messpunktzahlen bleiben erhalten.
- time_critical/toy_dataset_time_critical_weak_signal_cues.pdf:15x8,5cm,
  nur die beiden Signalansichten nebeneinander mit gemeinsamer y-Skala,
  ohne Gesamttitel; Teilüberschriften bleiben erhalten.
- time_critical/toy_dataset_time_critical.pdf:15x7,3cm,
  nur die beiden Signalansichten nebeneinander mit gemeinsamer y-Skala,
  ohne Gesamtüberschrift; die Teilgrafiktitel bleiben erhalten.
  Der freie obere Rand ist um 1,2 cm entfernt, ohne die Diagramme
  oder die Schrift zu skalieren.
- frequency/toy_dataset_sine_frequency_strong_irregular_3s.pdf:15x12,7cm.
- frequency/toy_dataset_sine_frequency_extreme_irregular_3s.pdf:15x12,7cm.
  Beide Frequenzvergleiche zeigen sechs Signalbeispiele in zwei Spalten,
  Die Diagramme zur Paketabstandsverteilung und Messpunktanzahl entfallen.
  Beide haben keinen Gesamttitel; Frequenzen und Messpunktzahlen stehen
  unverändert in den Teilüberschriften. Die gemeinsame Legende steht dicht
  unter den Zeitachsenbeschriftungen.
  Die Messpunktmarker haben 5pt² Fläche und 0,3pt Randstärke.

Die unteren Legenden der zweispaltigen Aktivitätsabbildung, des Abtastvergleichs,
der beiden zeitkritischen Abbildungen und der beiden Frequenzabbildungen haben
2,5 pt dicke Linien. Bei den Frequenzabbildungen sind die Legendenmarker doppelt
so groß wie die Messpunktmarker; die Messpunkte in den Diagrammen bleiben
unverändert. Die Kanallegende der 3×2-Variante verwendet ebenfalls 2,5 pt.

Bei beiden zeitkritischen PDFs sind die Signalachsen jeweils6,45cm breit.
Seitenränder und Zwischenraum sind reduziert, ohne Schrift oder Daten zu skalieren.

Legenden, Titelumbrüche und Achsenabstände sind an die Endgröße angepasst.
Signal- und Ereignislinien verwenden0,65pt Linienstärke; Achsen und Gitter
bleiben unverändert.
Im Abtastvergleich sind die Ereignisstriche auf0,35pt reduziert. Die
Messpunktmarker haben1,5pt Größe und0,4pt Randstärke.
Bei den zeitkritischen Beispielen entfallen die rechte Abweichungsansicht und
der Boxplot. Die gemeinsame Legende benennt die Geschwindigkeitsklassen.
Daten, Farben und Beispielauswahl bleiben
wie in den vorhandenen Plotfunktionen. Es wird kein Datensatz neu erzeugt.

Die Layoutprofile in src/visualization/common.py sind ausdrücklich einzelnen
Dateinamen zugeordnet. Andere Abbildungen werden nicht umformatiert. Ausgaben erfolgen
ausschließlich als PDF; es werden auch keine PNG-Vorschauen erzeugt.

Erneut erzeugen, vom Projektverzeichnis:

```bash
MPLCONFIGDIR=/tmp/toy-thesis-matplotlib .venv/bin/python scripts/plot_toy_thesis_figures.py
```

Das Skript verwendet vorhandene NPZ-Dateien unter data/processed/toy oder
ersatzweise data/generated. Zur Einbindung mit unveränderten12pt beispielsweise
includegraphics mit width=15cm verwenden, beziehungsweise width=linewidth,
wenn die LaTeX-Textbreite15cm beträgt. Weitere Skalierung verändert die
effektive Schriftgröße. Seitenbreiten, Schriften und Textgrenzen wurden geprüft.
