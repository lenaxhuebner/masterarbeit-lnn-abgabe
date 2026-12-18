# WISDOM: Paketverluste auf Validierungsfenstern

Echte Paketentfernung, gleiche gespeicherte Masken für alle Modelle, keine Auffüllung. Erstes und letztes Paket bleiben erhalten; 10/30/50/70 % aller50 Pakete werden im Inneren entfernt. IID bedeutet zufällig gewählte Positionen bei exakt festgelegter Verlustzahl; Block bedeutet eine zusammenhängende Lücke. Trainings-Seeds1–3, Masken-Seeds101–103; Mittelwertbildung nur über verbleibende Zustände. Δt wird aus den Zeitstempeln der verbleibenden Pakete neu berechnet, erster Abstand null. SD über Trainings-Seeds nach Mittelung der Maskenwiederholungen; kein Konfidenzintervall.

| Modell | Verlustmuster | Verlust | Seeds | Validierungs-Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| cfc | block | 10 % | 3 | 94.09 ± 0.41 % | 94.15 % |
| cfc | block | 30 % | 3 | 93.20 ± 0.47 % | 93.26 % |
| cfc | block | 50 % | 3 | 91.58 ± 0.51 % | 91.67 % |
| cfc | block | 70 % | 3 | 85.84 ± 0.65 % | 86.04 % |
| cfc | iid | 10 % | 3 | 93.90 ± 0.51 % | 93.95 % |
| cfc | iid | 30 % | 3 | 92.96 ± 0.45 % | 93.01 % |
| cfc | iid | 50 % | 3 | 90.91 ± 0.42 % | 90.96 % |
| cfc | iid | 70 % | 3 | 86.24 ± 0.33 % | 86.40 % |
| cfc | none | 0 % | 3 | 94.51 ± 0.34 % | 94.56 % |
| cfc_ncp | block | 10 % | 3 | 88.38 ± 1.50 % | 88.15 % |
| cfc_ncp | block | 30 % | 3 | 87.95 ± 1.34 % | 87.69 % |
| cfc_ncp | block | 50 % | 3 | 86.53 ± 1.08 % | 86.24 % |
| cfc_ncp | block | 70 % | 3 | 83.99 ± 1.05 % | 83.64 % |
| cfc_ncp | iid | 10 % | 3 | 88.59 ± 1.36 % | 88.36 % |
| cfc_ncp | iid | 30 % | 3 | 87.90 ± 1.62 % | 87.67 % |
| cfc_ncp | iid | 50 % | 3 | 86.80 ± 1.28 % | 86.55 % |
| cfc_ncp | iid | 70 % | 3 | 84.22 ± 1.10 % | 83.95 % |
| cfc_ncp | none | 0 % | 3 | 88.74 ± 1.51 % | 88.52 % |
| lstm | block | 10 % | 3 | 95.07 ± 0.46 % | 95.11 % |
| lstm | block | 30 % | 3 | 94.06 ± 0.17 % | 94.11 % |
| lstm | block | 50 % | 3 | 91.38 ± 0.78 % | 91.47 % |
| lstm | block | 70 % | 3 | 84.07 ± 1.16 % | 84.37 % |
| lstm | iid | 10 % | 3 | 94.97 ± 0.42 % | 95.01 % |
| lstm | iid | 30 % | 3 | 94.22 ± 0.26 % | 94.27 % |
| lstm | iid | 50 % | 3 | 91.71 ± 0.45 % | 91.76 % |
| lstm | iid | 70 % | 3 | 85.09 ± 0.86 % | 85.34 % |
| lstm | none | 0 % | 3 | 95.43 ± 0.49 % | 95.47 % |
| ltc | block | 10 % | 3 | 86.14 ± 1.94 % | 85.87 % |
| ltc | block | 30 % | 3 | 84.54 ± 1.66 % | 84.23 % |
| ltc | block | 50 % | 3 | 81.66 ± 1.31 % | 81.35 % |
| ltc | block | 70 % | 3 | 77.31 ± 0.96 % | 76.81 % |
| ltc | iid | 10 % | 3 | 86.41 ± 2.26 % | 86.11 % |
| ltc | iid | 30 % | 3 | 85.96 ± 1.88 % | 85.68 % |
| ltc | iid | 50 % | 3 | 85.93 ± 1.57 % | 85.71 % |
| ltc | iid | 70 % | 3 | 83.65 ± 1.24 % | 83.44 % |
| ltc | none | 0 % | 3 | 86.76 ± 2.41 % | 86.47 % |

Dies ist eine Robustheitsdiagnose auf bekanntem Validierungsbestand, kein Beleg für reale Funkpaketverluste oder Generalisierung auf neue Personen.
