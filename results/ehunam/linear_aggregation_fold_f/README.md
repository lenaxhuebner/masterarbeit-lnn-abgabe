# EHUNAM: Sequenzaggregation mit durchgehend linearem Kopf

Sechs neue Trainingsläufe: attention und last_attention, jeweils Seeds 1, 2, 3.
Alle verwenden einen linearen Klassifikationskopf ohne verborgene Schicht.
Die vorhandenen Varianten last und last_attention_max_attention_std werden
nicht neu trainiert. Die früheren nachträglichen Testauswertungen wurden
gelöscht; die Queue hängt nicht mehr von diesen Dateien ab
und stellt sie nicht wieder her.

Die Einstellungen stammen unverändert aus der ursprünglichen linearen
Referenz des Wochenendlaufs: Fold F, volle Trainingsmenge (11.064 Fenster),
2.762 Validierungsfenster, 2.854 Testfenster ausschließlich von Person F.
Batchgröße 8, maximal 100 Epochen, Early Stopping nach 15 Epochen ohne
verbesserten Validierungsverlust, Adam mit Lernrate 0,001, Weight Decay 0.
MLP-Encoder 241→32→32 mit GELU, LSTM mit zwei Schichten und je 39 Zuständen;
Längen-Bucketing und Normalisierung wie in der ursprünglichen Suche.

Pro Lauf bestimmt der minimale Validierungsverlust den Checkpoint. Dessen
Testleistung wird anschließend berichtet; sie steuert weder Trainingsdauer
noch Konfigurationsauswahl. Kein Hyperparameter-Tuning anhand der Testwerte.

Ausführung nacheinander über `scripts/queue_ehunam_linear_aggregation_fold_f.py`.
`plan.json` enthält die Konfigurationen, `status.json` den Fortschritt und
`queue.log` die Trainingsprotokolle. Abgeschlossene Jobs werden beim erneuten
Start wiederverwendet. Nach Abschluss enthält `comparison.json` die zwei neuen
Aggregationsvarianten mit Mittelwert und Stichprobenstandardabweichung des
Test-Macro-F1 über drei Seeds. Originalergebnisse werden nicht überschrieben.
Trainings-CSV-Dateien liegen ausschließlich unter results/, nicht unter figures/.

```bash
tail -f results/ehunam/linear_aggregation_fold_f/queue.log
```
