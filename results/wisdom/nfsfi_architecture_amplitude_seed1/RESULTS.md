# WISDOM: NFS-Fi-Aufbau auf Original-Amplituden

Abgeschlossen und geprüft: 4/4. Seed1, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 90.92 % | 90.93 % | 25 |
| gru98 | 67422 | 90.18 % | 90.37 % | 18 |
| cfc_real | 67654 | 94.29 % | 94.30 % | 62 |
| cfc_constant | 67654 | 92.38 % | 92.34 % | 42 |

Referenz: derselbe NFS-Fi-Aufbau auf Amplitudendifferenzen:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| gru64 | 80.73 % | 80.78 % |
| gru98 | 82.12 % | 81.95 % |
| cfc_real | 79.41 % | 79.45 % |
| cfc_constant | 80.37 % | 80.23 % |

Gleicher NFS-Fi-Aufbau, gleiche Anfangsgewichte und WISDOM-Trainingsparameter; nur die Eingabedarstellung unterscheidet sich. Ein explorativer Seed mit bekannter Validierung und aufnahmeüberlappendem Split.
