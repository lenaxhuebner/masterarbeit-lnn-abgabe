# WISDOM: NFS-Fi-Aufbau und drei Amplitudendarstellungen

Neue Läufe abgeschlossen und geprüft: 8/8; vier abgeschlossene Differenzreferenzen. Seed1, nur Validierung.

| Eingabe | Modell | Accuracy | Macro-F1 | Parameter |
|---|---|---:|---:|---:|
| differences | gru64 | 80.73 % | 80.78 % | 43078 |
| differences | gru98 | 82.12 % | 81.95 % | 67422 |
| differences | cfc_real | 79.41 % | 79.45 % | 67654 |
| differences | cfc_constant | 80.37 % | 80.23 % | 67654 |
| amplitude | gru64 | 90.92 % | 90.93 % | 43078 |
| amplitude | gru98 | 90.18 % | 90.37 % | 67422 |
| amplitude | cfc_real | 94.29 % | 94.30 % | 67654 |
| amplitude | cfc_constant | 92.38 % | 92.34 % | 67654 |
| zscore | gru64 | 87.03 % | 87.21 % | 43078 |
| zscore | gru98 | 86.52 % | 86.61 % | 67422 |
| zscore | cfc_real | 86.59 % | 86.68 % | 67654 |
| zscore | cfc_constant | 84.69 % | 84.87 % | 67654 |

Original-Amplituden enthalten das bisherige Clipping. Z-Score ist fenster-/kanalweise; Differenzen ohne Zeitdivision. Keine neue Parametersuche oder Testauswertung. Ein Seed und bekannte Validierung begrenzen die Aussage.
