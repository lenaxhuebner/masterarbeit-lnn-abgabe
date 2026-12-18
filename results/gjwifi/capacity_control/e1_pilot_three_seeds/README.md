# GJWiFi: Größenkontrolle und Wiederholungen über Trainings-Seeds

Pilot über dieselben drei früher ausgewählten E1-Testpersonen3/4/10
(leicht/schwierig/mittel), Trainings-Seeds1/2/3. Gemeinsame bestehende LOSO-
Splits, Hampel-Amplituden, aufnahmeweise Min-Max-Skalierung, native Zeiten.

| Modell | Zustandsdimension | Gesamtparameter |
|---|---:|---:|
| Bisheriges LSTM | 128 | 94.055 |
| Kleines LSTM | 63 | 33.930 |
| Bisheriger CfC | 128 | 34.215 |

63 ist die ganzzahlige LSTM-Zustandsgröße mit der nächsten Gesamtparameterzahl
zum bestehenden CfC bei unverändertem Paket-Encoder und Aggregationsverfahren.
Encoder90->64->32, GELU/Dropout0,1, Aggregation letzter Zustand plus Attention,
Maximum und attentiongewichtete Standardabweichung. Mit der Zustandsgröße
ändert sich auch die Breite der aggregierten Ausgabe/Klassifikatoreingabe;
das ist Teil der Größenkontrolle und keine perfekte isolierte Parameteränderung.

Gleiches Suchbudget für alle drei Modelle: Lernratenfaktoren0,3/1/3 auf
Basis0,0015, Seed1, je alle drei Personen. Ein gemeinsamer Faktor je Modell
wird nach dem gleich gewichteten mittleren Validierungsverlust der drei Folds
ausgewählt. Nicht personenspezifisch. Alle drei Entscheidungen werden vor
neuen Testauswertungen festgeschrieben. Seeds2/3 wiederholen den gewählten
Faktor in jedem Fold. Keine Abstimmung auf Paketverlust-Testergebnisse.

Höchstens100 Epochen, Early Stopping nach15 Epochen ohne Verbesserung des
Validierungsverlusts, Batch64, AdamW/Weight Decay0 wie im bisherigen t04-
Vergleich. Keine Trainingsverluste/Verlustaugmentation. 27 Suchkandidaten
einschließlich sechs wiederverwendeter Referenztrainings (Seed1/Faktor1,
LSTM128 und CfC128). 21 neue Suchtrainings plus18 Wiederholungen, also39 neue
Trainings und45 Kandidaten/Wiederholungen insgesamt. Gleiches Kandidaten-
und maximales Epochenbudget bedeutet nicht gleich viele tatsächlich gelernte
Epochen oder gleiche Rechenzeit. Neue Trainings verwenden `evaluate_test=false`.
Die wiederverwendeten Referenzen hatten frühere bekannte Tests; deren
Testkennzahlen gehen nicht in die Auswahl ein.

Abschließend werden alle27 gewählten Modell-/Person-/Seed-Checkpoints bei
0/30/50Prozent Zufalls- und Burst-Verlust (Burstlänge8) getestet, jeweils fünf
Masken bei positiven Stufen. Masken-Seeds1–5 und identische Fenster-/Masken-
Implementierung wie bisher, gepaart über Modelle und Trainings-Seeds.
Echte Zeitlücken bleiben erhalten, keine Interpolation. Bei wiederverwendeten
Checkpoints muss die saubere Testmetrik dem früheren Wert entsprechen.

`plan.json`: eingefrorenes Protokoll, Konfigurationen und Quellen-/Split-Hashes.
`selection.json`: drei ausgewählte Faktoren und alle Validierungsverluste.
`search/`, `final/`: Trainings-/Checkpoint-Ergebnisse. `evaluation/`: alle
Einzelbewertungen. `results_summary.json/csv`: zunächst Maskenmittel je
Person/Trainings-Seed, dann Seedmittel je Person, dann gleiche Personengewichte.
Vorläufige Gruppen enthalten ausschließlich Personen mit allen drei Seeds.

```bash
tail -f results/gjwifi/capacity_control/e1_pilot_three_seeds/queue.log
```

`queue_status.json` nennt den aktuellen Job und dessen Protokolldatei.
Datei`STOP_AFTER_CURRENT` stoppt zwischen Jobs. GPU-Prozesse laufen
sequenziell mit28Prozent PyTorch-Speicherlimit, Start ab2GiB freiem Speicher,
mindestens1GiB Plattenreserve und CUDA-Fallback bei NVML-Problemen.
Anfängliche Laufzeitschätzung6–9Stunden, abhängig von Early Stopping/GPU-Last.

Interpretation: Der Vergleich prüft, ob die kleinere Modellgröße oder der
bisherige einzelne Trainings-Seed den Robustheitsunterschied erklären können.
Die drei bewusst ausgewählten Pilotpersonen sind keine repräsentative
Populationsstichprobe. Alle Ergebnisse bleiben explorativ auf bekannten Tests.
Ein verbleibender Unterschied beweist keinen einzelnen CfC-Mechanismus und
keinen Vorteil kontinuierlicher Zeitverarbeitung.
