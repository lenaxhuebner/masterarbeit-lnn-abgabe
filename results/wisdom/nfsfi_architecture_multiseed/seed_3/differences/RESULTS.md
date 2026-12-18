# WISDOM: NFS-Fi-Aufbau, differences, Seed3

Abgeschlossen und geprüft: 4/4. Seed3, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 81.10 % | 81.03 % | 21 |
| gru98 | 67422 | 83.15 % | 82.85 % | 18 |
| cfc_real | 67654 | 78.90 % | 78.88 % | 23 |
| cfc_constant | 67654 | 78.39 % | 77.92 % | 18 |

Historische Referenz: gleicher Aufbau/Eingabe, Seed1:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 80.73 % | 80.78 % |
| gru98 | 82.12 % | 81.95 % |
| cfc_real | 79.41 % | 79.45 % |
| cfc_constant | 80.37 % | 80.23 % |

Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.
