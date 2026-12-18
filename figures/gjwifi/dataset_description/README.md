# GJWiFi: Datensatzbeschreibung

- [Amplitudenbeispiele](activity_amplitudes.pdf): sechs Aktivitäten, je ein
  1-s-Validierungsfenster von Person 2 aus Umgebung 1. Einheitliche Kanäle:
  Empfangsantenne 1, Subcarrier 1, 15 und 30. Tatsächliche Paketzeitpunkte,
  keine Interpolation oder zusätzliche Glättung. Die Darstellung verwendet
  die bestehende Hampel-Filterung und aufnahmeweise Min-Max-Skalierung pro
  Kanal des Modellvergleichs; dies sind keine unverarbeiteten CSI-Rohwerte.
  Beispiele werden nach mittlerer Paketanzahl gewählt, nicht nach visueller
  Trennbarkeit. Einzelbeispiele belegen keine allgemeine Klassentrennbarkeit.
- [Paketabstände](packet_intervals.pdf): Histogramm von 554.111 eindeutigen
  benachbarten Paketpaaren innerhalb der Validierungsfenster desselben
  E1-Folds. Überlappende Fenster zählen ein Paketpaar nur einmal.
  1.922 Fenster mit nativen Zeitstempeln einbezogen; 171 Fenster mit
  rekonstruierten Zeitstempeln ausgeschlossen. Keine Testdaten verwendet.
  Beide Achsen sind logarithmisch; geometrisch verteilte Histogrammgrenzen.
  Die gestrichelte Linie markiert 3,125 ms bei nominell 320 Paketen/s.

Median: 3,125 ms; Mittelwert: 3,211 ms; 99. Perzentil: 6,257 ms;
Maximum: 106,144 ms. Größere Abstände allein liefern keine gesicherte
Paketverlustquote. Die Statistik beschreibt abgedeckte Validierungsfenster,
nicht sämtliche Aufnahmen des Datensatzes.

PDF-Breite jeweils 16 cm, Computer Modern Roman in 12 pt, keine PNG-Ausgaben.
Amplitudenabbildung 16 cm hoch, Histogramm 9 cm hoch.

Skript: `scripts/plot_gjwifi_dataset_description.py`.
Beispiel-IDs, Auswahlregeln und Statistik:
`results/gjwifi/dataset_description/description_statistics.json`.
