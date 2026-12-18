# NFS-Fi: Nachtlauf zu Amplitudenmerkmalen

Startet erst nach erfolgreichem Abschluss aller 9 Ergebnisse aus amplitude_difference_confirmation_target1. 45 neue Trainingsläufe, seriell. Keine weiteren Downloads.

## 1. Amplitudenänderungen bei weiteren Personen

Zielpersonen 2 bis 5, Seeds 10/11/12; jeweils GRU ohne Zeit im Eingang, CfC mit echten und CfC mit konstanten direkten Zeitabständen: 36 Läufe. Seedweise zunächst alle Personen. Zielperson 1 wird aus dem vorherigen Versuch referenziert. Mittelung zuerst über Seeds je Person, dann gleich gewichtet über alle fünf Personen. Primär interessiert der gepaarte CfC-Vergleich echt minus konstant.

## 2. Kontrolle der Normalisierung

Zielperson 1, Seeds 10/11/12, gleiche drei Modelle: 9 Läufe mit 117 unveränderten veröffentlichten Amplitudenmerkmalen. Vergleich mit den vorhandenen 117-dimensionalen Z-Score-Läufen bei gleichen Splits, Initialisierungen und Hyperparametern. Damit wird die zusätzliche Normalisierung isoliert; RSSI, Phase und Zeit-Embedding fehlen in beiden Bedingungen. Die ursprüngliche offizielle Skalierung bleibt erhalten. Für normalisierten Seed 10 ist nur der gemeinsame Initialisierungshash aufgezeichnet; zusätzlich werden Modell, Seed, Parameterzahl und Trainingskonfiguration abgeglichen. Bei Seeds 11/12 wird auch der vollständige Initialisierungshash geprüft.

## Gemeinsames Protokoll

50 Epochen Vortraining und 200 Epochen Anpassung, Mean-Pooling, bisherige modellspezifische Lernraten und Regularisierung. Auswahl ausschließlich anhand des Validierungsverlusts. Keine neue Hyperparametersuche und keine zusätzliche Paketverlustaugmentation. Bekannte Testdaten: explorative Auswertung, kein neuer unabhängiger Bestätigungstest. Ein Zeitvorteil wird nicht vorausgesetzt. Zielperson 4 hat weiterhin kleine Klassen.

## Fortschritt

queue_status.json: laufender Auftrag und Pfad zum detaillierten Epochenlog. queue.log: Start und Abschluss jedes Auftrags. summary.json: Ergebnisse nach jedem Lauf. STOP_AFTER_CURRENT in diesem Ordner verhindert den nächsten Auftrag. Weniger als 1 GiB freier Speicher beendet die Warteschlange; GPU-Start erst ab 3 GiB freiem VRAM.

Geschätzte zusätzliche Dauer: 4 bis 6 Stunden, abhängig von paralleler GPU-Last.
