# WISDOM: kleinere Lernrate für LSTM und CfC

Beide Modelle verwenden Mittelwertbildung über alle50 Zustände der zweiten Schicht, dieselben50×50-Eingaben und1.517 Testfenster. Seed1.

| Modell | Lernrate | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |
|---|---:|---:|---:|---:|---:|
| LSTM | 0,001 | 94.79 % | 94.79 % | 44 | 34 |
| LSTM | 0,0003 | 94.79 % | 94.79 % | 71 | 61 |
| CFC | 0,001 | 89.06 % | 88.57 % | 31 | 21 |
| CFC | 0,0003 | 93.01 % | 92.98 % | 56 | 46 |

Einzige gewählte Änderung innerhalb einer Modellfamilie ist die Adam-Lernrate0,001→0,0003. Gleiche Initialisierung (LSTM mit Toleranz für CPU/GPU-Rundung), Seed, Architektur, Daten und übrige Optimierereinstellungen. Batch8, maximal100 Epochen, ursprüngliches EarlyStopping. Keine Test-basierte Auswahl oder weitere automatische Optimierung.

LSTM mit0,0003: Training 97.23 %, Validierung 95.75 %; lokale Gradientenmasse letzte zehn Pakete 8.32 %.

CFC mit0,0003: Training 94.95 %, Validierung 94.14 %; lokale Gradientenmasse letzte zehn Pakete 14.86 %.

Diagnose auf Training und Validierung am neu geladenen Modell; Sensitivität auf den ersten64 Validierungsfenstern. Ein einzelner Seed; Aufnahmen in mehreren Splits, keine Generalisierungsprüfung auf unbekannten Personen.
