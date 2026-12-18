# WISDOM: Amplitudendifferenzen, Seed1

Vorhandene Referenzen und neue Modelle mit amplitude differences; ausschließlich Validierung.

| Modell | Eingabe | Accuracy | Macro-F1 |
|---|---|---:|---:|
| lstm | original amplitude | 95.75 % | 95.81 % |
| lstm | window z-score | 77.00 % | 77.12 % |
| lstm | amplitude differences | 80.88 % | 80.88 % |
| cfc_real | original amplitude | 94.14 % | 94.24 % |
| cfc_real | window z-score | 72.82 % | 72.35 % |
| cfc_real | amplitude differences | 74.21 % | 74.07 % |
| cfc_constant | original amplitude | 93.70 % | 93.82 % |
| cfc_constant | window z-score | 73.26 % | 72.73 % |
| cfc_constant | amplitude differences | 75.68 % | 75.53 % |

Neue Läufe abgeschlossen und geprüft: 3/3. Keine Seedstreuung oder Signifikanzbehauptung.
