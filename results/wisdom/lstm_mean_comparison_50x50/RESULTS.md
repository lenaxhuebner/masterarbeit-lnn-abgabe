# WISDOM: LSTM und CfC mit Zustandsmittelwert auf50×50

Seed1; identische1.517 Testfenster, Kennzahlen aus gespeicherten Vorhersagen unabhängig geprüft.

| Modell | Test-Accuracy | Macro-F1 | Epochen |
|---|---:|---:|---:|
| LSTM letzter Zustand | 94.00 % | 93.93 % | 38 |
| LSTM Mittelwert | 94.79 % | 94.79 % | 44 |
| CfC letzter Zustand | 71.85 % | 71.30 % | 22 |
| CfC Mittelwert | 89.06 % | 88.57 % | 31 |

LSTM70→35, BatchNorm, Dense6; Mittelwert aller50 Zustände der zweiten Schicht. Gleiche Initialisierung wie die ursprüngliche LSTM-Architektur bei Seed1, numerisch geprüft mit Toleranz für CPU/GPU-QR-Rundung;49.136 Parameter, Adam0,001, Batch8, maximal100 Epochen und ursprüngliches EarlyStopping. Keine Test-basierte Auswahl.

lstm mit Mittelwert: 95.68 % Validierungs-Accuracy; 9.43 % lokaler Gradientenmasse auf den letzten zehn Paketen.

cfc mit Mittelwert: 87.69 % Validierungs-Accuracy; 15.94 % lokaler Gradientenmasse auf den letzten zehn Paketen.

Sensitivität auf denselben ersten64 Validierungsfenstern; die Auslese schafft direkte Wege von früheren Zuständen zur Vorhersage, kein Beweis längerer rekurrenter Erinnerung. Ein Seed, Fenster derselben Aufnahmen in mehreren Splits, kein Test auf unbekannten Personen. LSTM erhält Amplituden, CfC zusätzlich echte Paketabstände; Unterschiede zwischen Modellfamilien bleiben bestehen.
