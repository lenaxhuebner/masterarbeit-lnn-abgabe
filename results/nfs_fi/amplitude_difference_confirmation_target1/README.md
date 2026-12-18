# Amplitudenänderungen: Wiederholung für Zielperson 1

Drei Seeds (10, 11, 12), GRU ohne Zeit im Eingang sowie CfC mit echten bzw. konstanten direkten Zeitabständen. Seed 10 wird unverändert wiederverwendet; sechs neue Trainingsläufe.

117 Amplitudenänderungen zwischen benachbarten Paketen und ein Nullkanal; erster Vektor null. Keine Normalisierung, keine Division durch den Zeitabstand, kein Zeit-Embedding, keine Verlustaugmentation. Unveränderter Split, Mean-Pooling, 50 Epochen Vortraining und 200 Epochen Anpassung; Checkpointauswahl anhand Validierungsverlust.

Primär: gepaarter Unterschied CfC echt minus konstant. Mittelwerte und Stichprobenstandardabweichungen über Seeds, nicht Personen. Ergebnisse bleiben explorativ: nur eine Zielperson und bereits betrachteter Testsplit.

Fortschritt: queue_status.json und seed_11_cfc_real.log usw. STOP_AFTER_CURRENT verhindert den nächsten Lauf.
