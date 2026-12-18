# Vergleich: letzter CfC-Zustand gegen Zustandsmittelwert

Dieser Versuch untersucht die Aggregation der Zustände. Ausgehend vom zuletzt
abgeschlossenen 50×50-Versuch wird nur die Auslese geändert:

- Bisher: zweite CfC-Schicht liefert den letzten Zustand, anschließend Dense6.
- Neuer Lauf: zweite CfC-Schicht liefert alle50 Zustände, arithmetisches Mittel
  über die Paketachse, anschließend derselbe Dense6-Klassifikator.

Das Mittel gewichtet Pakete gleich, nicht die verstrichene Zeit. Die echten
Paketabstände werden weiterhin beiden CfC-Schichten in Sekunden übergeben.
Es werden keine Lücken aufgefüllt oder Zeitstempel verändert.

Gleicher ursprünglicher 50×50-Bestand mit12.285/1.365/1.517 Fenstern für
Training/Validierung/Test; identische Fensterreihenfolge und Datenprüfsummen.
Seed1, CfC70→35, Backbone64×1, Adam0,001, Batch8, maximal100 Epochen;
ursprüngliches EarlyStopping auf val_loss mit Geduld10 und Start ab Epoche6.
Die Parameterzahl bleibt42.244. Anfangsgewichte sind dieselben gespeicherten
PyTorch-Gewichte wie beim bisherigen50×50-CfC. Numerisch vor Trainingsstart
geprüft: [aggregation_verification.json](aggregation_verification.json).

Trainingsstart und unveränderte Skriptkopien:
`../runs/cfc_70_35_original50x50_mean_seconds_seed1/`.
Abschlussprüfung mit `scripts/finalize_wisdom_cfc50.py --readout mean`:
Kennzahlen aus gespeicherten Vorhersagen nachrechnen, Testfenster abgleichen,
SavedModel neu laden und ausschließlich auf Training/Validierung diagnostizieren.
Kein Nachtrainieren oder Auswählen von Einstellungen anhand der Testwerte.

Die Sensitivitätsdiagnose verwendet dieselben ersten64 Validierungsfenster
und dieselbe normalisierte Gradientenmessung wie bisher. Der Mittelwert gibt
früheren Zuständen einen direkten Weg zur Vorhersage. Eine breitere lokale
Sensitivität belegt deshalb allein keine längere rekurrente Erinnerung.

Ein einzelner Seed; Training und Test enthalten Fenster derselben Aufnahmen.
Dies ist kein Test auf unbekannten Personen oder Räumen.

[Status](status.json), [Ergebnisbericht nach Abschluss](RESULTS.md).
