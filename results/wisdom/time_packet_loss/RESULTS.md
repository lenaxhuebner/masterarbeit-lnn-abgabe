# CfC: Nutzen der Zeitinformation bei Paketverlusten

900/900 Fälle abgeschlossen. Alle Auswertungen auf denselben1.365 Validierungsfenstern; feste Gewichte, kein Training und keine Testauswertung.

Vier bestehende Trainingsbedingungen, jeweils Seeds1–3. Pro Verlustfall identische gespeicherte Masken aus dem Nachtpaket, drei Masken-Seeds101–103. Zufällig gewählte Positionen bei fester Verlustanzahl (Dateikürzel iid) und zusammenhängende Lücken; Randpakete erhalten. Gemittelt wird nur über verbleibende Zustände. SD über Trainings-Seeds nach Mittelung der Maskenwiederholungen.

## Vergleich der Trainingsbedingungen mit ihrer ursprünglichen Zeitübergabe

### Zufällige Verluste

| Trainingsbedingung | 0 % | 10 % | 30 % | 50 % | 70 % |
|---|---:|---:|---:|---:|---:|
| measured_seconds | 94.51 ± 0.34 % (n=3) | 93.90 ± 0.51 % (n=3) | 92.96 ± 0.45 % (n=3) | 90.91 ± 0.42 % (n=3) | 86.24 ± 0.33 % (n=3) |
| constant_seconds | 93.99 ± 0.71 % (n=3) | 93.54 ± 1.04 % (n=3) | 92.72 ± 0.80 % (n=3) | 90.64 ± 1.09 % (n=3) | 85.68 ± 0.87 % (n=3) |
| measured_train_mean | 94.24 ± 0.31 % (n=3) | 93.80 ± 0.39 % (n=3) | 92.16 ± 0.21 % (n=3) | 89.43 ± 0.35 % (n=3) | 82.98 ± 0.94 % (n=3) |
| constant_train_mean | 94.53 ± 0.53 % (n=3) | 93.92 ± 0.65 % (n=3) | 92.82 ± 0.56 % (n=3) | 90.67 ± 0.35 % (n=3) | 86.41 ± 0.35 % (n=3) |

### Zusammenhängende Verluste

| Trainingsbedingung | 0 % | 10 % | 30 % | 50 % | 70 % |
|---|---:|---:|---:|---:|---:|
| measured_seconds | 94.51 ± 0.34 % (n=3) | 94.09 ± 0.41 % (n=3) | 93.20 ± 0.47 % (n=3) | 91.58 ± 0.51 % (n=3) | 85.84 ± 0.65 % (n=3) |
| constant_seconds | 93.99 ± 0.71 % (n=3) | 93.56 ± 0.66 % (n=3) | 92.76 ± 0.95 % (n=3) | 90.53 ± 0.81 % (n=3) | 85.19 ± 1.21 % (n=3) |
| measured_train_mean | 94.24 ± 0.31 % (n=3) | 93.60 ± 0.51 % (n=3) | 92.79 ± 0.29 % (n=3) | 90.92 ± 0.40 % (n=3) | 85.71 ± 0.97 % (n=3) |
| constant_train_mean | 94.53 ± 0.53 % (n=3) | 94.02 ± 0.58 % (n=3) | 93.01 ± 0.48 % (n=3) | 91.09 ± 0.20 % (n=3) | 86.52 ± 0.62 % (n=3) |

## Austausch der Zeitangaben bei identischen Gewichten

### Trainiert mit measured_seconds

| Zeitangabe bei Vorhersage | Ohne Verlust | 70 % zufällig | 70 % Block |
|---|---:|---:|---:|
| measured | 94.51 ± 0.34 % (n=3) | 86.24 ± 0.33 % (n=3) | 85.84 ± 0.65 % (n=3) |
| constant | 94.41 ± 0.40 % (n=3) | 86.15 ± 0.35 % (n=3) | 85.96 ± 0.47 % (n=3) |
| gap_aware_nominal | 94.41 ± 0.40 % (n=3) | 86.24 ± 0.31 % (n=3) | 85.86 ± 0.62 % (n=3) |

### Trainiert mit measured_train_mean

| Zeitangabe bei Vorhersage | Ohne Verlust | 70 % zufällig | 70 % Block |
|---|---:|---:|---:|
| measured | 94.24 ± 0.31 % (n=3) | 82.98 ± 0.94 % (n=3) | 85.71 ± 0.97 % (n=3) |
| constant | 93.60 ± 1.50 % (n=3) | 85.90 ± 1.11 % (n=3) | 85.10 ± 0.29 % (n=3) |
| gap_aware_nominal | 93.60 ± 1.50 % (n=3) | 81.35 ± 1.38 % (n=3) | 84.39 ± 0.47 % (n=3) |

measured: echte Zeitabstände verbleibender Pakete. constant: pro verbleibendem Schritt immer der mittlere Trainingsabstand, ohne Kompensation ausgefallener Pakete. gap_aware_nominal: mittlerer Trainingsabstand mal Abstand der bekannten ursprünglichen Paketindizes; berücksichtigt künstlich entfernte Pakete, aber keine ursprünglichen Zeitvariationen. Diese zusätzliche Kontrolle verwendet die in der Simulation bekannten Paketpositionen; sie ist kein Nachweis, dass diese Information im realen Betrieb ohne Zeitstempel vorläge. train_mean teilt die jeweils übergebenen Sekunden durch den ausschließlich im Training bestimmten Mittelwert. Erster Abstand bleibt null.

Der Trainingsvergleich vergleicht unterschiedlich trainierte Modelle; der Austausch der Zeiteingabe untersucht dieselben Gewichte und kann eine Verteilungsverschiebung verursachen. Beide Ergebnisse sind getrennt zu interpretieren. Feste Fensteraufteilung mit Aufnahmen in mehreren Splits, explorative Robustheitsdiagnose. Referenzen aus dem Nachtpaket werden mit Prüfsummen und einem numerischen Reload-Abgleich wiederverwendet.
