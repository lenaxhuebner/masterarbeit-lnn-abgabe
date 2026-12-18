# WISDOM: CfC mit ursprünglichen 50×50-Eingaben und Mittelwert aller Zustände

Seed 1, gleiche 1.517 Testfenster für LSTM und CfC; Kennzahlen und Fensterreihenfolge unabhängig geprüft.

| Modell | Test-Accuracy | Macro-F1 | Epochen | Parameter gesamt |
|---|---:|---:|---:|---:|
| LSTM 50×50 | 94.00 % | 93.93 % | 38 | 49136 |
| CfC letzter Zustand | 71.85 % | 71.30 % | 22 | 42244 |
| CfC Mittelwert aller Zustände | 89.06 % | 88.57 % | 31 | 42244 |

CfC: 70→35 Zustände, Backbone 64×1, echte Paketabstände in Sekunden, erster Abstand null; Batchgröße 8, Adam 0,001, maximal 100 Epochen, ursprüngliches Early Stopping. 12.285 Trainings- und 1.365 Validierungsfenster. Eingaben und Aufteilung unverändert vom Originalcode.

Einzige Modelländerung: arithmetischer Mittelwert aller 50 Zustände der zweiten CfC-Schicht vor demselben Klassifikator. Identische gespeicherte Anfangsgewichte, identische Parameterzahl und Initialisierung, keine Zeitgewichtung.

lstm: 94.73 % Validierungs-Accuracy; 34.37 % der lokalen Gradientenmasse auf den letzten zehn Paketen (erste 64 Validierungsfenster).

cfc: 87.69 % Validierungs-Accuracy; 15.94 % der lokalen Gradientenmasse auf den letzten zehn Paketen (erste 64 Validierungsfenster).

Der Mittelwert verbessert die Test-Accuracy in diesem Seed um17,21
Prozentpunkte gegenüber dem letzten Zustand; der Abstand zum LSTM beträgt
4,94 Prozentpunkte. EarlyStopping nach31 Epochen, Bestgewichte aus Epoche21.
Die letzten zehn Pakete enthalten beim bisherigen CfC98,73 % der lokalen
Gradientenmasse, mit Mittelwert15,94 %. Der Mittelwert schafft direkte Wege
von früheren Zuständen zur Klassifikation; dies allein beweist keine längere
rekurrente Erinnerung. Gleiche Einstellungen, Anfangsgewichte und Daten sind
zusätzlich in `controlled_comparison_checks.json` geprüft.

Die Sensitivität ist eine lokale Diagnose, kein allgemeiner Beweis der Gedächtniskapazität. Gegenüber 100×48 ändern sich Fensterlänge, Unterträger und Fensteraufteilung; es ist kein gepaarter Vergleich. Die 50×50-Fenster enthalten ebenfalls Aufnahmen in mehreren Splits; kein Test auf unbekannten Personen. Ein einzelner Seed und keine Auswahl anhand der Testwerte.

[Trainingsmetriken](../runs/cfc_70_35_original50x50_mean_seconds_seed1/metrics.json) · [Diagnose](../cfc_mean_diagnostics_50x50/diagnostics.json)
