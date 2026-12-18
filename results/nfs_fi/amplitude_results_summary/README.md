# NFS-Fi: konsolidierte Amplitudenexperimente

Keine neuen Trainingsläufe. Alle Hauptkennzahlen wurden aus den gespeicherten Testvorhersagen reproduziert. Analyse umfasst den Amplituden-/Differenzvergleich und seine Kontrollen; frühere370-Merkmals-Screenings und der ursprüngliche testgesteuerte Demo-Lauf bleiben getrennte historische Vorversuche.

## Hauptvergleich

Fünf Zielpersonen, je drei Seeds, Amplitudendifferenzen, Mean-Pooling,50 PT-/200 FT-Epochen, validierungsbasierte Checkpointwahl. Bestehende modellspezifische Trainingsparameter, keine neue Lernratenauswahl in allen fünf Folds.

| Modell | Parameter | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| GRU64 | 51914 | 83.09 % | 81.08 % |
| GRU98 | 76258 | 83.57 % | 81.90 % |
| CfC echt | 76490 | 87.62 % | 86.47 % |
| CfC konstant | 76490 | 87.37 % | 85.96 % |

Zuerst Mittel über Seeds je Zielperson, dann gleiche Gewichtung aller fünf Personen.5222 unterschiedliche Testaufnahmen über die fünf Zieldomänen; jede Aufnahme wird je Modell unter drei Seeds vorhergesagt. Kein unabhängiges n=15 für Personen. Überlappende Quelltrainingsmengen und bekannte explorative Tests begrenzen Signifikanz-/Generalisierungsaussagen.

Der CfC liegt in allen fünf Personenmitteln über GRU98 und in14/15 gepaarten Seed-Vergleichen. Keine Behauptung statistischer Signifikanz. Die größere GRU kontrolliert Parameterzahl, nicht alle Optimierungseinflüsse.

## Klassenweise Erkenntnisse

Die größten F1-Gewinne des CfC gegenüber GRU98 (gleiche Gewichtung von Personen/Seeds):

- Sweeping: +9.73 Prozentpunkte.
- Drawing Circle: +8.32 Prozentpunkte.
- Zig/Zag: +7.04 Prozentpunkte.

Phone Typing ist mit ca.+0,05 Prozentpunkten praktisch gleichauf. Klassenweise Unterschiede zeigen, wo der Vorteil entsteht, nicht welchen internen Mechanismus ein Netz gelernt hat. Zielperson4 hat bei Drawing Circle nur drei Testbeispiele; Klassenmetriken können dort stark schwanken.

## Kernaussagen und Grenzen

- Der CfC-Vorsprung besteht im untersuchten Differenzprotokoll trotz annähernd gleicher Parameterzahl.
- Konstante Zeitabstände erreichen fast dieselben Ergebnisse. Exakte Zeiten erklären den größten Teil des Modellvorsprungs nicht.
- Normale117er-Amplituden und aufnahmeweiser Z-Score wurden bisher nur für Zielperson1 über drei Seeds verglichen. Dort sind GRU/CfC ohne zusätzlichen Z-Score ähnlich stark, mit Z-Score deutlich schwächer. Kein pauschales Modellranking über alle Eingaben.
- Die Komponentenuntersuchung mit gleicher Zahl von LR-Kandidaten gilt nur für Zielperson1. Adaptive Mischung scheint hilfreich; Größenausgleich verändert zusätzlich den Backbone. Kein isolierter Nachweis von Kontinuität.
- AutoNCP/LTC haben andere Parameterzahlen. LTC auf normalen Amplituden ist instabil; der schwache Seed bleibt im Mittelwert.
- Paketverlust nach sauberem Training ist eine Inferenz-Robustheitsanalyse, keine Verlustaugmentation. Masken zuerst innerhalb Seed mitteln; nicht als unabhängige Trainingsläufe zählen.
- Vorzeichen- und GRU-Zeiteingabe-Piloten haben nur einen Seed und werden getrennt ausgewiesen.
- Keine weiteren Varianten erforderlich, um diese begrenzten Aussagen zu berichten. Für einen stärkeren Architekturvergleich wäre dieselbe LR-Suche für GRU98 und CfC in den übrigen vier Personen der relevante offene Kontrollversuch. Er wurde hier nicht gestartet.

## Dateien

- experiment_overview.csv/json: kompakte Übersicht aller hier zusammengeführten Versuchsgruppen, mit Scope und Streuungsdefinition.
- main_per_target.csv und main_runs.csv: Hauptvergleich je Person und Seed.
- per_class_runs.csv und per_class_equal_target_mean.csv: Precision/Recall/F1 und Support.
- paired_errors.csv: gepaarte richtige/falsche Vorhersagen auf identischen Aufnahmen; keine Signifikanztests.
- confusion_counts/: Zählmatrizen je Person/Seed. confusion_percent/: mittlere zeilennormierte Anteile, gleiche Personengewichte.
- main_comparison.json: zusammengefasste Hauptanalyse und Support je Person/Klasse.
- provenance.json: Quellenhashes und Prüfungen.

PDF-Abbildungen: figures/nfs_fi/amplitude_results_summary. Computer Modern Roman12pt,16cm Breite, keine PNG-Dateien. Confusion-Matrizen sind Mittel von Zeilenanteilen über Personen und Seeds und dürfen nicht als neue unabhängige Aufnahmen interpretiert werden. Positiver Wert in einer Differenzmatrix bedeutet außerhalb der Diagonale mehr Fehlzuordnungen, auf der Diagonale höheren Recall.

Reproduktion: data/processed/wimans/env/bin/python scripts/summarize_nfsfi_amplitude_results.py
