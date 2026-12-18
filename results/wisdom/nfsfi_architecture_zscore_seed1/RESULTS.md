# WISDOM: NFS-Fi-Aufbau auf Fenster-Z-Score

Abgeschlossen und geprüft: 4/4. Seed1, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 87.03 % | 87.21 % | 19 |
| gru98 | 67422 | 86.52 % | 86.61 % | 13 |
| cfc_real | 67654 | 86.59 % | 86.68 % | 37 |
| cfc_constant | 67654 | 84.69 % | 84.87 % | 21 |

Referenz: derselbe NFS-Fi-Aufbau auf Amplitudendifferenzen:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 80.73 % | 80.78 % |
| gru98 | 82.12 % | 81.95 % |
| cfc_real | 79.41 % | 79.45 % |
| cfc_constant | 80.37 % | 80.23 % |

Gleicher NFS-Fi-Aufbau, gleiche Anfangsgewichte und WISDOM-Trainingsparameter; nur die Eingabedarstellung unterscheidet sich. Ein explorativer Seed mit bekannter Validierung und aufnahmeüberlappendem Split.
