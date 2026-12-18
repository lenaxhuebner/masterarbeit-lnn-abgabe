# WISDOM: NFS-Fi-Aufbau, differences, Seed2

Abgeschlossen und geprüft: 4/4. Seed2, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 82.78 % | 82.64 % | 33 |
| gru98 | 67422 | 82.12 % | 82.00 % | 17 |
| cfc_real | 67654 | 76.92 % | 76.83 % | 16 |
| cfc_constant | 67654 | 78.83 % | 78.70 % | 15 |

Historische Referenz: gleicher Aufbau/Eingabe, Seed1:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 80.73 % | 80.78 % |
| gru98 | 82.12 % | 81.95 % |
| cfc_real | 79.41 % | 79.45 % |
| cfc_constant | 80.37 % | 80.23 % |

Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.
