# WISDOM: NFS-Fi-Aufbau, amplitude, Seed2

Abgeschlossen und geprüft: 4/4. Seed2, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 93.70 % | 93.73 % | 52 |
| gru98 | 67422 | 93.26 % | 93.28 % | 38 |
| cfc_real | 67654 | 92.53 % | 92.67 % | 53 |
| cfc_constant | 67654 | 91.28 % | 91.31 % | 25 |

Historische Referenz: gleicher Aufbau/Eingabe, Seed1:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 90.92 % | 90.93 % |
| gru98 | 90.18 % | 90.37 % |
| cfc_real | 94.29 % | 94.30 % |
| cfc_constant | 92.38 % | 92.34 % |

Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.
