# Versuch3: CfC mit Paketverlusten im Training

Untersucht wird, ob Training mit Paketverlusten die Nutzung echter
Zeitabstände verbessert. Sechs neue Läufe, echte bzw. konstante Sekundenabstände,
jeweils Seeds1–3. Unveränderte CfC-Zellen70→35, Backbone64×1, Mittelwert,
Adam0,0003 und42.244 Parameter. Keine zusätzliche Zeitskalierung.

Training verwendet ausschließlich die bisherigen12.285 Trainingsfenster.
Je Epoche frische Masken und zufällige Fensterreihenfolge. Batch8,
Ausgangsfenster50×50, Verlustanteile0/10/30/50/70 %, zufällige Positionen
mit fester Anzahl oder eine zusammenhängende Lücke. Erstes/letztes Paket
bleiben erhalten. Raten sind über Batches annähernd gleich verteilt.
Kein Auffüllen: je Batch echte Sequenzlängen50/45/35/25/15.
Batch-Normalisierung und Mittelwert sehen ausschließlich erhaltene Pakete.

Für beide Zeitmodi eines Seeds sind Anfangsgewichte, Fensterreihenfolge
und Paketmasken identisch. Eigene lokale NumPy-Zufallsströme sichern diese
Kopplung unabhängig von TensorFlow. Epochenspezifische Reihenfolge- und
Maskenprüfsummen werden gespeichert und nach jedem Paar verglichen.
Echte Δt werden nach Entfernung aus den verbleibenden Zeitstempeln
rekonstruiert; konstante Δt entsprechen immer dem mittleren Trainingsabstand.
Erster Abstand null. Zwischen Seeds ändern sich Gewichte und Trainingsstrom.

Modellwahl auf einer festen Verlustmischung der1.365 Validierungsfenster:
273 Fenster pro Verlustanteil, separate feste Masken mit Seed202 und gleiche
Masken für alle sechs Läufe. Jedes Validierungsfenster erscheint genau einmal
pro Epoche. Ursprüngliches EarlyStopping auf gemischtem val_loss:
min_delta0,0001, Geduld10, Start ab Epoche6, maximal100 Epochen.
Beste Gewichte werden auch beim Epochenlimit ausdrücklich wiederhergestellt.

Anschließend erneute Validierung auf den unveränderten Masken-Seeds101–103
aus den früheren Verlusttests, inklusive sauberer Fenster. Vorhersagen mit
echten, konstanten und nominalen lückenbewussten Zeitabständen bei festen
Gewichten:450 neue Auswertungsfälle. Die letzte Kontrolle verwendet die
bekannten simulierten Paketpositionen und setzt keinen real verfügbaren
Fehlpaketzähler voraus. Kein Testbestand geladen oder ausgewertet.

Die alten Referenzen wurden auf vollständiger Validierung ausgewählt,
die neuen auf Verlustmischungen. Der Referenzvergleich ändert deshalb auch
das Auswahlkriterium; der primäre Zeitvergleich sind die neu gepaarten Läufe.
Alle Ergebnisse sind Validierungsdiagnosen auf bekannter Fensteraufteilung,
keine Prüfung auf neue Personen. SD über Trainings-Seeds, nach Mittelung der
Maskenwiederholungen.

Vorab geprüft: identische Paarströme, alle Sequenzlängen, vollständige feste
Validierungsmischung und fünf verworfene GPU-Trainingsbatches mit dynamischer
Sequenzlänge und XLA. Vorabdateien `preflight_*.json`.

Queue: `scripts/run_wisdom_loss_augmented.py`.
[Status](status.json) · [Protokoll](protocol.json) ·
[Trainingsbericht](RESULTS.md) · [Verlustauswertung nach Abschluss](evaluation/RESULTS.md).
