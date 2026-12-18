# WISDOM: fensterweise Standardisierung, Seed1

Vorhandene Original-Amplitudenreferenzen und neue standardisierte Modelle; ausschließlich Validierung.

| Modell | Eingabe | Accuracy | Macro-F1 |
|---|---|---:|---:|
| lstm | original amplitude | 95.75 % | 95.81 % |
| lstm | window z-score | 77.00 % | 77.12 % |
| cfc_real | original amplitude | 94.14 % | 94.24 % |
| cfc_real | window z-score | 72.82 % | 72.35 % |
| cfc_constant | original amplitude | 93.70 % | 93.82 % |
| cfc_constant | window z-score | 73.26 % | 72.73 % |

Fehlende standardisierte Zeilen sind noch nicht abgeschlossen. Keine Seedstreuung oder Signifikanzbehauptung.
