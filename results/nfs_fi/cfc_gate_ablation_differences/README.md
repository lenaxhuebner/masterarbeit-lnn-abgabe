# CfC: Untersuchung der zeitabhängigen Mischung

Zielperson 1, identischer Split, Amplitudendifferenzen (117 plus Nullkanal), Mean-Pooling, keine zusätzliche Normalisierung oder Paketverlustaugmentation.

## Varianten und tatsächlich genutzte Parameter

| Variante | Backbone | Parameter |
|---|---:|---:|
| Vollständiger CfC | 128 | 76.490 |
| CfC ohne expliziten Zeitterm | 128 | 68.234 |
| CfC mit fester Mischung 0,5 | 128 | 59.978 |
| CfC ohne Zeitterm, ähnliche Größe | 154 | 76.580 |
| CfC feste Mischung, ähnliche Größe | 192 | 76.426 |
| GRU mit 98 Hidden Units | — | 76.258 |

Vollständiger CfC: g=sigmoid(a(z)*dt+b(z)), h=(1-g)*tanh(ff1(z))+g*tanh(ff2(z)), z=Backbone(Eingabe,vorheriger Zustand). Ohne Zeit: g=sigmoid(b(z)); time_a ist vollständig entfernt. Feste Mischung: g=0,5, beide Zeitköpfe entfernt. Es werden keine inaktiven Gewichte als Kapazität gezählt. Alle registrierten Parameter erhalten Gradienten. Zeitunabhängige Varianten erhalten dieselben Amplitudendifferenzen; die Zellberechnung ignoriert dt strukturell. Vollständiger CfC verwendet die gemessenen Abstände in Sekunden.

Die beiden breiteren Backbone-Kontrollen gleichen die entfernten Parameter auf weniger als 0,12 Prozent Abweichung aus. Damit lässt sich ein Kapazitätsverlust als Erklärung prüfen. Verbreiterung ist selbst eine Architekturänderung und kein perfekter kausaler Kontrollversuch.

## Gleicher Umfang der Lernratensuche

Je Variante Faktoren 0,3 / 1 / 3 auf die bisherigen Lernraten: CfC PT0,0001; GRU PT0,001; alle FT-MLP0,003 und FT-rekurrent0,0009. Faktoren skalieren alle drei Lernraten gemeinsam. Bisheriges Weight Decay bleibt modellspezifisch: PT CfC0,001/GRU0,01, FT alle0,001. Für alle Kandidaten 50 PT- und 200 FT-Epochen. Gleiche Anzahl Kandidaten und Epochen, keine identische Rechenzeit oder identischen absoluten Lernraten.

18 Suchläufe mit Seed10. Auswahl des PT-Checkpoints anhand Quellvalidierung, anschließend FT-Checkpoint und Lernrate anhand Zielvalidierungsverlust. Während der Suche gibt es keinen Test-DataLoader. Alle sechs Entscheidungen werden vor neuer Testauswertung in selection.json festgehalten. Danach Test der ausgewählten Seed10-Checkpoints und zwölf Wiederholungsläufe mit Seeds11/12 ohne erneute Lernratenauswahl. Insgesamt 30 Trainingsläufe und 18 finale Ergebnisse.

## Interpretation und Grenzen

Vergleich bei gleicher Backbonebreite und zusätzlich ähnlicher Gesamtparameterzahl. Primär: vollständiger CfC versus No-Time und feste Mischung, jeweils auch mit Größenausgleich; GRU erhält denselben Suchumfang. Hinweise auf die Bedeutung einzelner Mechanismen sind möglich, ein allgemeiner Nachweis von Kontinuität nicht. Bekannter explorativer Testsplit, nur eine Zielperson und 60 Zielvalidierungsaufnahmen. Seed10 zur Auswahl genutzt, Seeds11/12 feste Wiederholungen. Mittelwert/SD über Seeds nicht als unabhängige Personen interpretieren. Alle Varianten berichten.

## Fortschritt

queue_status.json: aktuelle Aufgabe und detailliertes Log. queue.log: Start/Abschluss aller Aufgaben. Suchlogs search_00.log bis search_17.log; danach evaluate_00.log bis evaluate_05.log und repeat_00.log bis repeat_11.log. Protokoll und Quellcodesnapshots liegen vor Beginn fest. STOP_AFTER_CURRENT verhindert den nächsten Auftrag. Mindestens3 GiB freier VRAM und1 GiB Plattenreserve. Andere Trainings bleiben unberührt. Erwartete Dauer ca.3 bis5 Stunden.
