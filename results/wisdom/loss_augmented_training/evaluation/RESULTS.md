# Zeitinformation nach Training mit Paketverlusten

450 neue Inferenzfälle, sechs neue Modelle; Validierung ausschließlich auf denselben1.365 Fenstern. Trainings-Seeds1–3; Evaluationsmasken101–103 unverändert aus früheren Versuchen. Training mit frischen Verlustmasken je Epoche; separate feste Auswahlmasken202. Keine Testauswertung.

## Zufällige Verluste: ursprünglicher Zeitmodus des jeweiligen Modells

| Training | Zeitmodus | 0 % | 10 % | 30 % | 50 % | 70 % |
|---|---|---:|---:|---:|---:|---:|
| Vollständige Fenster | measured | 94.51 ± 0.34 % | 93.90 ± 0.51 % | 92.96 ± 0.45 % | 90.91 ± 0.42 % | 86.24 ± 0.33 % |
| Vollständige Fenster | constant | 93.99 ± 0.71 % | 93.54 ± 1.04 % | 92.72 ± 0.80 % | 90.64 ± 1.09 % | 85.68 ± 0.87 % |
| Mit Verlusten | measured | 93.36 ± 1.38 % | 93.44 ± 1.38 % | 93.32 ± 1.36 % | 92.93 ± 0.70 % | 91.14 ± 0.51 % |
| Mit Verlusten | constant | 92.16 ± 0.76 % | 92.37 ± 0.67 % | 92.64 ± 0.66 % | 92.52 ± 0.33 % | 90.88 ± 0.03 % |

## Zusammenhängende Verluste: ursprünglicher Zeitmodus des jeweiligen Modells

| Training | Zeitmodus | 0 % | 10 % | 30 % | 50 % | 70 % |
|---|---|---:|---:|---:|---:|---:|
| Vollständige Fenster | measured | 94.51 ± 0.34 % | 94.09 ± 0.41 % | 93.20 ± 0.47 % | 91.58 ± 0.51 % | 85.84 ± 0.65 % |
| Vollständige Fenster | constant | 93.99 ± 0.71 % | 93.56 ± 0.66 % | 92.76 ± 0.95 % | 90.53 ± 0.81 % | 85.19 ± 1.21 % |
| Mit Verlusten | measured | 93.36 ± 1.38 % | 93.20 ± 1.39 % | 92.92 ± 1.22 % | 92.00 ± 0.80 % | 89.80 ± 0.42 % |
| Mit Verlusten | constant | 92.16 ± 0.76 % | 92.45 ± 0.91 % | 92.16 ± 0.43 % | 91.45 ± 0.36 % | 89.55 ± 0.13 % |

## Unveränderte Gewichte: mit echten Zeiten und Verlusten trainiert

| Zeitangabe bei Vorhersage | Ohne Verlust | 70 % zufällig | 70 % Block |
|---|---:|---:|---:|
| measured | 93.36 ± 1.38 % | 91.14 ± 0.51 % | 89.80 ± 0.42 % |
| constant | 93.33 ± 1.37 % | 91.06 ± 0.44 % | 89.92 ± 0.39 % |
| gap_aware_nominal | 93.33 ± 1.37 % | 91.12 ± 0.42 % | 89.75 ± 0.36 % |

SD ist die Stichprobenstandardabweichung über Trainings-Seeds nach Mittelung der drei Maskenwiederholungen. gap_aware_nominal verwendet bekannte simulierte Paketpositionen, kein allgemein verfügbarer Fehlpaketzähler. Inferenz-Austausch kann Verteilungsverschiebungen verursachen. Die neuen Modelle wurden auf gemischtem Validierungsverlust ausgewählt, die alten Referenzen auf vollständigen Fenstern; der Referenzvergleich ändert deshalb auch das Auswahlkriterium. Der gepaarte neue Zeitvergleich hält Training, Initialisierung und Validierungsmasken sonst gleich. Fenster derselben Aufnahmen in mehreren Splits; keine Generalisierungsprüfung auf unbekannten Personen.
