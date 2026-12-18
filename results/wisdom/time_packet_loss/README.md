# CfC-Zeitinformation bei Paketverlust

Untersucht wird der Einfluss der Zeitinformation bei Paketverlust. Die
Auswertung verwendet die zwölf vorhandenen CfC-Modelle: vier
Trainingsbedingungen × Seeds1–3, jeweils50×50, Mittelwert, Adam0,0003.

Primärer Vergleich: jede Trainingsbedingung mit ihrer ursprünglichen
Zeitübergabe auf denselben Verlustmasken aus dem Nachtpaket auswerten.
Zusätzlich bleiben Gewichte fest und nur die Zeitangabe bei der Vorhersage
wird verändert. Diese beiden Vergleiche getrennt interpretieren.

Drei Inferenzbedingungen in der jeweiligen Trainings-Zeiteinheit:

- `measured`: echte Abstände zwischen verbleibenden Paket-Zeitstempeln.
- `constant`: je verbleibendem Schritt mittlerer Trainingsabstand; entfernt
  sowohl ursprüngliche Unregelmäßigkeit als auch zusätzliche Lückeninformation.
- `gap_aware_nominal`: Abstand der bekannten ursprünglichen Paketpositionen
  mal mittlerer Trainingsabstand. Kontrolliert Information über künstlich
  entfernte Pakete ohne echte Zeitvariationen. Benutzt die aus der Simulation
  bekannten Paketpositionen, keine allgemein verfügbare Information über
  verlorene reale Pakete vorausgesetzt.

Bei `train_mean` werden die Sekunden durch denselben mittleren
Trainingsabstand geteilt. Der erste Abstand bleibt null. Alle Mittelwerte
stammen ausschließlich aus Trainingsdaten.

Feste1.365 Validierungsfenster; Verlustanteile0/10/30/50/70 %. Zufällige
Positionen bei exakt festgelegter Verlustanzahl sowie zusammenhängende
Lücken; erstes und letztes Paket erhalten. Masken-Seeds101–103; identische
gespeicherte Masken und Prüfsummen wie im Nachtpaket. Tatsächliche
Paketentfernung, Mittelwert nur über verbleibende Zustände, kein Auffüllen.
Insgesamt900 Fälle:12 Checkpoints ×3 Inferenzbedingungen ×25 Maskenfälle.

SD wird über drei Trainings-Seeds berechnet, nachdem Maskenwiederholungen
je Seed gemittelt wurden. Gepaarte Unterschiede verwenden dieselben Seeds
und Masken. Kein Signifikanz- oder Gleichwertigkeitsnachweis aus drei Seeds.

Prüfungen: gleiche Daten/Optimierer/Initialisierungen innerhalb eines Seeds,
Modell-Reload, Sequenzlängenwechsel, Masken-Prüfsummen, korrekt skalierte
Zeiteingaben, Referenzvorhersagen und endliche normierte Wahrscheinlichkeiten.
Vorhandene passende Vorhersagen werden nach numerischem Abgleich unverändert
wiederverwendet. Alle neuen Vorhersagen bleiben gespeichert.

Der Austausch der Inferenzzeit kann eine Verteilungsverschiebung gegenüber
dem Training verursachen. Keine Testauswertung oder Modellwahl anhand von
Verlustwerten. Bekannter Validierungsbestand mit Aufnahmen in mehreren
Splits; explorative Robustheitsdiagnose.

[Status](status.json) · [Ergebnisse](RESULTS.md) · [Protokoll](protocol.json) ·
[Rohwerte](results.csv) · [Gepaarte Inferenzunterschiede](paired_inference_differences.json).
