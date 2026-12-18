# NFS-Fi: Fehleranalyse des Hauptvergleichs

- [Klassenweiser F1-Vorsprung](per_class_f1_gain.pdf)
- [GRU64](confusion_gru_no_time.pdf)
- [GRU98](confusion_gru98.pdf)
- [CfC mit echter Zeit](confusion_cfc_real.pdf)
- [CfC mit konstanter Zeit](confusion_cfc_constant.pdf)
- [Differenz CfC echt minus GRU98](confusion_cfc_minus_gru98.pdf)

Amplitudendifferenzen, fünf Zielpersonen, drei Seeds. Zeilennormierung zuerst innerhalb Person/Seed, anschließend gleiche Gewichtung. Keine Zusammenfassung zu künstlich unabhängigen zusätzlichen Aufnahmen. Zeilen wahr, Spalten vorhergesagt. Positive Off-Diagonalwerte in der Differenzmatrix sind mehr Verwechslungen. Der klassenweise F1 wird separat je Person/Seed berechnet, nicht aus der gemittelten Matrix.

[Ergebnisbericht](../../../results/nfs_fi/amplitude_results_summary/README.md), [CSV-Übersicht](../../../results/nfs_fi/amplitude_results_summary/experiment_overview.csv).
