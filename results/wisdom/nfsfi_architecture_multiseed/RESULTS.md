# WISDOM: NFS-Fi-Aufbau über drei gepaarte Seeds

Neue Läufe geprüft: 24/24; inklusive Seed1 insgesamt 36/36. Nur Validierung.

| Eingabe | Modell | Seeds | Accuracy in % | Macro-F1 in % |
|---|---|---:|---:|---:|
| amplitude | gru64 | 3/3 | 92.06 ± 1.45 | 92.09 ± 1.46 |
| amplitude | gru98 | 3/3 | 91.77 ± 1.54 | 91.85 ± 1.46 |
| amplitude | cfc_real | 3/3 | 92.94 ± 1.19 | 92.99 ± 1.19 |
| amplitude | cfc_constant | 3/3 | 92.21 ± 0.86 | 92.22 ± 0.86 |
| zscore | gru64 | 3/3 | 87.06 ± 0.11 | 87.08 ± 0.19 |
| zscore | gru98 | 3/3 | 86.47 ± 0.30 | 86.56 ± 0.35 |
| zscore | cfc_real | 3/3 | 86.01 ± 0.78 | 86.10 ± 0.74 |
| zscore | cfc_constant | 3/3 | 84.98 ± 0.45 | 85.09 ± 0.38 |
| differences | gru64 | 3/3 | 81.54 ± 1.09 | 81.48 ± 1.01 |
| differences | gru98 | 3/3 | 82.47 ± 0.59 | 82.26 ± 0.51 |
| differences | cfc_real | 3/3 | 78.41 ± 1.32 | 78.39 ± 1.38 |
| differences | cfc_constant | 3/3 | 79.19 ± 1.04 | 78.95 ± 1.18 |

## Gepaarter Zeitvergleich: echter minus konstanter CfC

| Eingabe | Seeds | Accuracy-Differenz in pp | F1-Differenz in pp |
|---|---:|---:|---:|
| amplitude | 3/3 | +0.73 ± 1.50 | +0.77 ± 1.57 |
| zscore | 3/3 | +1.03 ± 1.22 | +1.02 ± 1.11 |
| differences | 3/3 | -0.78 ± 1.22 | -0.56 ± 1.43 |

Mittelwert ± Stichproben-SD(ddof1). Gruppen mit weniger als3 Seeds sind vorläufig. Keine Auswahl des besten Seeds, keine neue Testauswertung oder Signifikanzbehauptung. Trainingseeds variieren auf demselben bekannten Fenstersplit.
