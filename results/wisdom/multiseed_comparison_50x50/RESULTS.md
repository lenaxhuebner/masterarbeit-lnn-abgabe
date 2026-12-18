# WISDOM: drei Seeds für LSTM und CfC

Seeds 1, 2 und 3; 50×50-Eingaben, Mittelwert aller Zustände der zweiten Schicht, Adam 0,0003. Datenaufteilung bleibt fest: 12.285 Trainings-, 1.365 Validierungs- und 1.517 Testfenster. Seed 1 aus vorhandenen abgeschlossenen Läufen übernommen.

| Modell | Test-Accuracy: Mittel ± SD | Macro-F1: Mittel ± SD |
|---|---:|---:|
| LSTM | 94.35 ± 0.38 % | 94.32 ± 0.40 % |
| CFC | 93.76 ± 0.73 % | 93.72 ± 0.72 % |

SD ist die Stichprobenstandardabweichung über Trainings-Seeds, kein Konfidenzintervall.

| Modell | Seed | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |
|---|---:|---:|---:|---:|---:|
| LSTM | 1 | 94.79 % | 94.79 % | 71 | 61 |
| LSTM | 2 | 94.13 % | 94.09 % | 65 | 55 |
| LSTM | 3 | 94.13 % | 94.08 % | 59 | 49 |
| CFC | 1 | 93.01 % | 92.98 % | 56 | 46 |
| CFC | 2 | 93.80 % | 93.77 % | 91 | 81 |
| CFC | 3 | 94.46 % | 94.41 % | 63 | 53 |

Architektur, Lernrate und EarlyStopping unverändert; Seed variiert Initialisierung und Trainingsreihenfolge. CfC verwendet echte Paketabstände in Sekunden, ohne zusätzliche Zeitskalierung. Alle vorab festgelegten Seeds ausgewertet, keine Auswahl des besten Seeds. Prüfung von Daten, Konfiguration, Vorhersagen, unterschiedlichen Initialisierungen und Modell-Reload erfolgreich. Drei Seeds messen nur Trainingsstreuung auf derselben Aufteilung; Fenster derselben Aufnahmen liegen in mehreren Splits.
