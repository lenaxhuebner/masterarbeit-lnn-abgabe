# Zeitskalierungsdiagnose mit Amplitudendifferenzen

Zielperson 1, unveränderter Split und 118-dimensionale Eingabe: 117 Amplitudendifferenzen plus Nullkanal, erster Vektor null. Keine zusätzliche Amplitudennormalisierung, keine Verlustaugmentation und kein Zeit-Embedding. Mean-Pooling, CfC hidden64/backbone128.

## Bedingungen

- real_scaled: gemessener Zeitabstand geteilt durch den Mittelwert positiver Quelltrainingsabstände. Die Unregelmäßigkeit bleibt erhalten, die mittlere Größenordnung wird 1.
- constant_one: alle gültigen Abstände außer dem ersten sind 1.

Erster Abstand und Padding bleiben in beiden Fällen 0. Amplitudendifferenzen bleiben unverändert und werden nicht durch Zeit geteilt.

## Lernratenauswahl und Wiederholungen

Für jede Zeitbedingung drei Faktoren 0,3 / 1 / 3 auf die bisherigen Lernraten: PT 0,0001; FT MLP 0,003; FT rekurrent 0,0009. Gleicher Suchumfang, jeweils 50 Epochen Vortraining und 200 Epochen Anpassung. Weight Decay bleibt PT/FT 0,001.

Sechs Suchläufe mit Seed 10: Auswahl je Bedingung anhand des kleinsten Zielvalidierungsverlusts, nach Auswahl des PT-Checkpoints anhand Quellvalidierung. Kein Test-DataLoader während der Suche. Beide Entscheidungen werden vor Testauswertung in selection.json gespeichert. Anschließend Test der ausgewählten Seed-10-Checkpoints und vier Wiederholungsläufe mit Seeds 11/12, ohne erneute Lernratenauswahl. Insgesamt zehn Trainingsläufe und sechs endgültige Modellergebnisse.

Die bestehenden GRU- und CfC-Ergebnisse ohne Zeitskalierung dienen als Referenzen. Die GRU erhält keine neue Lernratensuche; dieser Versuch ist eine CfC-spezifische Diagnose, kein neuer gleich budgetierter Modell-Tuningvergleich.

Nur eine Zielperson und bekannte explorative Testdaten. Seed 10 dient der Validierungsauswahl; Seeds 11/12 sind Wiederholungen mit festgehaltenen Einstellungen. Die kleine Zielvalidierung enthält 60 Aufnahmen. Ergebnisse unabhängig vom Vorzeichen des Zeitvorteils berichten.

## Fortschritt

queue_status.json enthält den aktuellen Auftrag und das detaillierte Epochenlog. queue.log zeigt Start und Abschluss der einzelnen Aufträge. Die ersten sechs Logs heißen search_00.log bis search_05.log. Nach Auswahl: selection.json; nach Testauswertung: summary.json. STOP_AFTER_CURRENT verhindert den nächsten Auftrag. GPU-Start erst ab 3 GiB freiem VRAM, mindestens 1 GiB Festplattenreserve. Andere Trainings werden nicht angehalten.
