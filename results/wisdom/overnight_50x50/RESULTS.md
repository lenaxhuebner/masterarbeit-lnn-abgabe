# WISDOM: Nachtpaket auf50×50

Abgeschlossene neue Trainingsläufe: 19/19. Status: [status.json](status.json).

Alle Modelle mit Mittelwertbildung, Adam0,0003, Batch8 und ursprünglichem EarlyStopping. Zeitvergleich und neue CfC-NCP/LTC-Varianten ausschließlich auf Validierung; nur die vorab festgelegte Seed-Erweiterung ergänzt Testwerte.

## LSTM/CfC: Testwerte über fünf Seeds

| Modell | Zeitbedingung | Seeds | Accuracy ± SD | Macro-F1 ± SD |
|---|---|---:|---:|---:|
| CfC | measured_seconds | 5 | 93.59 ± 0.79 % | 93.55 ± 0.77 % |
| LSTM | measured_seconds | 5 | 94.58 ± 0.56 % | 94.56 ± 0.57 % |

## Vier Modellfamilien: Validierung über drei Seeds

| Modell | Zeitbedingung | Seeds | Accuracy ± SD | Macro-F1 ± SD |
|---|---|---:|---:|---:|
| CfC | measured_seconds | 3 | 94.51 ± 0.34 % | 94.56 ± 0.33 % |
| CfC-NCP | measured_seconds | 3 | 88.74 ± 1.51 % | 88.52 ± 1.60 % |
| LSTM | measured_seconds | 3 | 95.43 ± 0.49 % | 95.47 ± 0.49 % |
| LTC | measured_seconds | 3 | 86.76 ± 2.41 % | 86.47 ± 2.63 % |

## CfC-Zeitvergleich: Validierung über drei Seeds

| Modell | Zeitbedingung | Seeds | Accuracy ± SD | Macro-F1 ± SD |
|---|---|---:|---:|---:|
| CfC | constant_seconds | 3 | 93.99 ± 0.71 % | 94.08 ± 0.68 % |
| CfC | constant_train_mean | 3 | 94.53 ± 0.53 % | 94.59 ± 0.56 % |
| CfC | measured_seconds | 3 | 94.51 ± 0.34 % | 94.56 ± 0.33 % |
| CfC | measured_train_mean | 3 | 94.24 ± 0.31 % | 94.30 ± 0.29 % |

Vor Ende der Reload-Prüfung können Validierungs-Accuracy-Werte aus der passenden History-Epoche stammen; Macro-F1 wird dann nicht geschätzt. Nach Abschluss stammen saubere Validierungswerte aus der Inferenz neu geladener Modelle. SD ist die Stichprobenstandardabweichung (ddof1), kein Konfidenzintervall. CfC-NCP hat70 Neuronen mit sechs Motor-Ausgängen; Mittelung der Logits vor Softmax. LTC hat70→35 Zustände und sechs ODE-Unterschritte. Wiring-Seed des NCP bleibt22222; Trainings-Seeds variieren die Gewichte. Keine Parameterbudget-Angleichung. Zeitnormierung verwendet ausschließlich den mittleren Trainingsabstand.

[Paketverlust-Auswertung](packet_loss/RESULTS.md) · [Protokoll](protocol.json) · [Einzelergebnisse](comparison.csv).

Feste Datenaufteilung mit Aufnahmen in mehreren Splits; keine Generalisierungsaussage zu unbekannten Personen. Frühere Testvergleiche bleiben explorativ. Alle festgelegten Seeds werden berichtet, keine Auswahl des besten Seeds.
