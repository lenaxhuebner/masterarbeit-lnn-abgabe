# WISDOM: CfC mit ursprünglichen 50×50-Eingaben

Seed 1, gleiche 1.517 Testfenster für LSTM und CfC; Kennzahlen und Fensterreihenfolge unabhängig geprüft.

| Modell | Test-Accuracy | Macro-F1 | Epochen | Parameter gesamt |
|---|---:|---:|---:|---:|
| LSTM 50×50 | 94.00 % | 93.93 % | 38 | 49136 |
| CfC 50×50 | 71.85 % | 71.30 % | 22 | 42244 |

CfC: 70→35 Zustände, Backbone 64×1, echte Paketabstände in Sekunden, erster Abstand null; Batchgröße 8, Adam 0,001, maximal 100 Epochen, ursprüngliches Early Stopping. 12.285 Trainings- und 1.365 Validierungsfenster. Eingaben und Aufteilung unverändert vom Originalcode.

lstm: 94.73 % Validierungs-Accuracy; 34.37 % der lokalen Gradientenmasse auf den letzten zehn Paketen (erste 64 Validierungsfenster).

cfc: 72.60 % Validierungs-Accuracy; 98.73 % der lokalen Gradientenmasse auf den letzten zehn Paketen (erste 64 Validierungsfenster).

Die Sensitivität ist eine lokale Diagnose, kein allgemeiner Beweis der Gedächtniskapazität. Gegenüber 100×48 ändern sich Fensterlänge, Unterträger und Fensteraufteilung; es ist kein gepaarter Vergleich. Die 50×50-Fenster enthalten ebenfalls Aufnahmen in mehreren Splits; kein Test auf unbekannten Personen. Ein einzelner Seed und keine Auswahl anhand der Testwerte.

[Trainingsmetriken](../runs/cfc_70_35_original50x50_seconds_seed1/metrics.json) · [Diagnose](../cfc_diagnostics_50x50/diagnostics.json)
