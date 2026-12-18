# WiMANS: ergänzte F1-Scores

Berechnung ausschließlich aus gespeicherten Vorhersagen, kein erneutes Training und keine neue GPU-Auswertung.

`summary.csv` / `summary.json`: Mittelwerte und Stichprobenstandardabweichungen. `per_run.csv`: einzelne Seeds bzw. Verlustmasken. `per_class.csv`: Precision, Recall, F1 und Support je Aktivität. `provenance.json`: Quellenhashes und numerische Prüfungen. Alle Werte in den Dateien liegen zwischen 0 und 1.

Macro-F1 gewichtet die neun ursprünglichen Aktivitäten gleich; Micro-F1 summiert deren TP/FP/FN vor der Berechnung. Beim Multi-Person-Versuch werden alle festen Personenpositionen einzeln berücksichtigt. Mehrfachvorhersagen bleiben erhalten (ursprüngliche Sigmoid-Schwelle), keine Umwandlung in Argmax. Abwesenheit entspricht neun negativen Zielen und wird nicht als zehnte Aktivität ergänzt. Falsch vorhergesagte Aktivitäten bei Abwesenheit zählen als False Positives. Korrekte Abwesenheit steigert den Aktivitäts-F1 nicht durch True Negatives. `present_macro_f1` ist zusätzlich nur auf echte Anwesende eingeschränkt und daher eine andere Kennzahl.

Die Ein-Personen-Aufgabe wird separat ausgewiesen. Die Hauptmodelle LSTM haben zehn Trainingsseeds; der CfC nur einen unvollständigen Lauf. Paketverlust: jeweils nur Trainingsseed39, Streuung über drei Verlustmasken statt Trainingsseeds. Die bisherigen testbasiert ausgewählten Checkpoints bleiben eine Einschränkung. Keine unabhängigen zusätzlichen Testdaten.
