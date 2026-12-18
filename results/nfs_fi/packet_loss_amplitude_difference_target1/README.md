# Blockweiser Paketverlust: Amplituden und Amplitudenänderungen

Zielperson 1, Trainings-Seeds 10/11/12. Vorhandene sauber trainierte GRU-, CfC-Echtzeit- und CfC-Konstantzeit-Checkpoints werden unverändert ausgewertet. Kein erneutes Training. 0, 30, 50 und 70 Prozent zusätzlicher blockweiser Paketverlust; bei Verlust jeweils Masken-Seeds 101/102/103. 180 Auswertungen insgesamt.

Beide Eingaben erhalten exakt dieselben ausgewählten Pakete: 117 veröffentlichte Amplitudenmerkmale ohne zusätzlichen Z-Score bzw. 117 Änderungen plus bisherigem Nullkanal. Änderungen werden erst NACH Entfernen der Pakete zwischen den verbleibenden Amplituden berechnet. Keine Informationen aus entfernten Zwischenpaketen. Erste Änderung null.

Bei Echtzeit werden die gemessenen Abstände über die Lücke aufsummiert. Der separat mit konstanten Abständen trainierte CfC erhält weiterhin seinen aus den Quelltrainingsdaten bestimmten festen Abstand je verbleibendem Schritt. Es gibt keine Interpolation und keine neuen Pakete. Erster und letzter Messpunkt bleiben erhalten; die echte Gesamtdauer bleibt damit gleich.

Identische Masken für beide Darstellungen, alle Modelle und Trainings-Seeds; Masken sind über die Verluststufen geschachtelt und als NPZ gespeichert. 0-Prozent-Vorhersagen werden exakt mit den bestehenden Vorhersagen verglichen. Numerische Vorprüfung prüft die Berechnung nach Paketentfernung und das Aufsummieren der Zeit.

Zusammenfassung: Mittelung über drei Masken innerhalb jedes Trainings-Seeds, anschließend Mittelwert und Stichprobenstandardabweichung über die drei Trainings-Seeds. Masken gelten nicht als zusätzliche unabhängige Trainingsläufe. Nur eine Zielperson und bereits betrachteter Testsplit: explorativer Robustheitstest. Verlust ist synthetisch und erlaubt keine Aussage über die ursprüngliche Paketverlustrate.

Fortschritt: status.json und evaluation.log. STOP_AFTER_CURRENT stoppt zwischen vollständigen Bedingungen. Ergebnisse: summary.json; Zeilenprotokoll metrics.jsonl; Vorhersagen und Masken NPZ.
