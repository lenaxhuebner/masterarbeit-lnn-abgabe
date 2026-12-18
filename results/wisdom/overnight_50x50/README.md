# Nachtpaket: Zeitinformation, weitere Seeds und vier Modellfamilien

Festgelegter Umfang:19 neue Trainingsläufe, danach Validierungs- und
Paketverlustdiagnose. Geschätzt etwa6–10 Stunden auf der bisherigen GPU;
die tatsächliche Dauer hängt von EarlyStopping und Auswertung ab.

| Gruppe | Neue Läufe | Einstellungen | Abschließende Auswertung |
|---|---:|---|---|
| CfC-NCP/LTC | 6 | beide Modelle, Seeds1–3,50×50, Mittelwert, Adam0,0003 | Validierung |
| CfC-Zeitangaben | 9 | drei neue Bedingungen, Seeds1–3 | Validierung |
| Weitere LSTM/CfC-Seeds | 4 | Seeds4/5, bisherige Mittelwert-Konfiguration | Test, gleiche feste Konfiguration |

Alle verwenden den vorhandenen50×50-Bestand, Batch8 und das ursprüngliche
EarlyStopping mit maximal100 Epochen. Datenaufteilung bleibt fest:
12.285 Training,1.365 Validierung,1.517 Test. Keine Auswahl des besten Seeds
und keine automatische zusätzliche Hyperparametersuche.

CfC-NCP verwendet70 Neuronen mit39/25/6 Schichtgrößen, Wiring-Seed22222 und
Sparsity0,2. Mittelwert der sechs Motor-Logits über alle Pakete vor Softmax.
LTC hat zwei Schichten70→35 und sechs ODE-Unterschritte; Mittelwert der
zweiten Schicht vor Dense6. Kein Mixed Memory. CfC-NCP/LTC verwenden echte
Sekundenabstände. NCP-Verdrahtung bleibt über Seeds gleich; Gewichte ändern
sich. Gesamtparameter einschließlich fester Masken: NCP26.765, LTC61.556;
die Modelle sind nicht im Parameterbudget angeglichen. Bei LTC bleiben wie
in unserem Projekt die ungenutzten Ausgabe-Affinparameter erhalten.

Der CfC-Zeitvergleich enthält vier Bedingungen: bestehende echte Sekunden
als Referenz, konstante mittlere Trainingsabstände, echte Abstände geteilt
durch den mittleren Trainingsabstand und konstant1. Der erste Abstand ist
immer null. Skalierungswert ausschließlich aus Trainings-Zeitstempeln.
Die drei neuen Bedingungen werden mit Seeds1–3 trainiert. Keine Änderung
an Carrier-Auswahl, Amplituden, Fensteraufteilung oder Architektur.

Paketverlustdiagnose auf Validierung: alle vier Modellfamilien mit gleichen
Trainings-Seeds1–3, Verlustanteile10/30/50/70 %, je drei Masken-Seeds101–103.
Zufällige Positionen bei exakt festgelegter Anzahl sowie eine einzelne
zusammenhängende Lücke. Erstes und letztes Paket bleiben erhalten; die
Verlustanteile beziehen sich auf alle50 Pakete. Alle Modelle erhalten
dieselben gespeicherten Masken. Pakete werden tatsächlich entfernt, ohne
Auffüllen. Größere Δt entstehen aus den Zeitstempeln verbleibender Pakete;
Mittelwertbildung nur über deren Zustände. LSTM erhält keine zusätzliche
Zeitinformation. Kein Training mit künstlichen Verlusten in diesem Paket.

Vorabprüfungen: PyTorch/TensorFlow-Ausgaben und Gradienten für neue
Initialisierungen, identische Gewichte bei geänderter Auslese, Mittelwert,
variable Sequenzlängen, reproduzierbare Verlustmasken, akkumulierte Δt und
je ein verworfener GPU-Trainingsbatch für NCP/LTC. Dateien: `preflight_*.json`.

Reihenfolge: NCP1, LTC1, drei Zeitvarianten Seed1, LSTM/CfC Seeds4/5,
NCP/LTC Seeds2/3, Zeitvarianten Seeds2/3, dann Modell-Reload und Paketverluste.
Einzelne Trainingsfehler werden protokolliert; unabhängige weitere Läufe
werden trotzdem versucht. Ein unvollständiges Paket wird ausdrücklich als
`completed_with_errors` markiert.

Nach jedem Training wird der Zwischenbericht aktualisiert. Die abschließende
Modellprüfung lädt alle neuen Modelle und vergleicht unveränderte sowie
verkürzte Sequenzverarbeitung. Neue Validierungsvorhersagen werden mit den
gespeicherten Vorhersagen abgeglichen. Rohwerte und Masken bleiben gespeichert.
SD bezeichnet die Stichprobenstandardabweichung über Trainings-Seeds; bei
Verlusttests werden zuerst Maskenwiederholungen je Trainings-Seed gemittelt.

Grenzen: Fenster derselben Aufnahmen liegen in mehreren Splits; Ergebnisse
belegen keine Generalisierung auf unbekannte Personen. Frühere Testwerte
wurden bereits mehrfach betrachtet und bleiben explorativ. Neue Modell-
und Zeitvarianten werden in diesem Paket ausschließlich auf Validierung
verglichen.

[Status](status.json) · [Festgelegtes Protokoll](protocol.json) ·
[Zwischen-/Ergebnisbericht](RESULTS.md) · [Verlustdiagnose](packet_loss/RESULTS.md).
