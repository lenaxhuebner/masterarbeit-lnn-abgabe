# WISDOM: NFS-Fi-Aufbau, amplitude, Seed3

Abgeschlossen und geprüft: 4/4. Seed3, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 91.58 % | 91.63 % | 23 |
| gru98 | 67422 | 91.87 % | 91.90 % | 23 |
| cfc_real | 67654 | 92.01 % | 92.00 % | 35 |
| cfc_constant | 67654 | 92.97 % | 93.01 % | 37 |

Historische Referenz: gleicher Aufbau/Eingabe, Seed1:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 90.92 % | 90.93 % |
| gru98 | 90.18 % | 90.37 % |
| cfc_real | 94.29 % | 94.30 % |
| cfc_constant | 92.38 % | 92.34 % |

Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.
