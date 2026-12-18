# WISDOM: NFS-Fi-Aufbau, zscore, Seed2

Abgeschlossen und geprüft: 4/4. Seed2, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 86.96 % | 86.86 % | 21 |
| gru98 | 67422 | 86.15 % | 86.20 % | 15 |
| cfc_real | 67654 | 86.30 % | 86.36 % | 20 |
| cfc_constant | 67654 | 84.76 % | 84.86 % | 21 |

Historische Referenz: gleicher Aufbau/Eingabe, Seed1:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 87.03 % | 87.21 % |
| gru98 | 86.52 % | 86.61 % |
| cfc_real | 86.59 % | 86.68 % |
| cfc_constant | 84.69 % | 84.87 % |

Fester bisheriger Validierungssplit. Gleiche Gewichte/Trainingsreihenfolge innerhalb eines Seeds über Eingaben, neue Initialisierung zwischen Seeds. Keine neue Testauswertung.
