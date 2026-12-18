# WISDOM: NFS-Fi-Modellaufbau auf Amplitudendifferenzen

Abgeschlossen und geprüft: 4/4. Seed1, ausschließlich Validierung.

| Modell | Parameter | Accuracy | Macro-F1 | Beste Epoche |
|---|---:|---:|---:|---:|
| gru64 | 43078 | 80.73 % | 80.78 % | 23 |
| gru98 | 67422 | 82.12 % | 81.95 % | 24 |
| cfc_real | 67654 | 79.41 % | 79.45 % | 26 |
| cfc_constant | 67654 | 80.37 % | 80.23 % | 21 |

Referenz, bisheriger zweischichtiger Aufbau auf denselben Differenzen:

| Modell | Accuracy | Macro-F1 |
|---|---:|---:|
| lstm | 80.88 % | 80.88 % |
| cfc_real | 74.21 % | 74.07 % |
| cfc_constant | 75.68 % | 75.53 % |

Andere Architektur/Framework/Initialisierung; GRU ersetzt die frühere LSTM. Ein Seed, bekannter Fenstersplit. Kein isolierter Nachweis eines MLP- oder Zeitnutzens.
