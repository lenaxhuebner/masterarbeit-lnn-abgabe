# WISDOM: Beschreibung des verwendeten Datensatzes

Die PDFs beschreiben die 18 in unseren Versuchen verwendeten HAR-Aufnahmen
und deren Originalcode-Aufbereitung mit 50 Paketen × 50 Amplitudenkanälen.
Sie beschreiben nicht den vollständigen veröffentlichten WISDOM-Bestand.
Es wurden keine neuen Modelle trainiert oder ausgewertet.

- [Datensatzübersicht](wisdom_dataset_overview.pdf): Fensterzahl je Klasse
  und Aufnahmeort sowie Aufbereitung und bisherige Train-/Val-/Test-Aufteilung.
- [Zeitstruktur](wisdom_sampling_and_window_duration.pdf): Verteilung aller
  inneren Paketabstände und Dauer der 50-Paket-Fenster je Klasse. Intervalle
  über Aufnahme- oder Fenstergrenzen werden nicht gebildet. Eine Empfangslücke
  belegt keinen Paketverlust.
- [Eingabebeispiel](wisdom_input_window_example.pdf): Amplitudenmatrix und
  zugehörige Paketabstände eines Trainingsfensters der Klasse Gehen. Auswahl
  anhand der Nähe zur medianen Dauer der Gehfenster im Training, ohne
  Modellvorhersagen. Amplituden werden mit Original-Clipping dargestellt;
  die Matrix zeigt Kanäle gegen Paketindex, keine gleichmäßige physikalische
  Zeitachse. 50 Pakete haben 49 innere Intervalle.
- [Paketabstände separat](wisdom_delta_t_example.pdf): eigenständige Darstellung
  von Δt zum Vorgänger für dasselbe Trainingsfenster wie im Eingabebeispiel.
  Kompaktes Format 15 × 5 cm, Computer Modern Roman mit physisch 12 TeX-pt.
  Verbindungslinie und alle 49 Messpunktmarker sind KIT-Blau `#4664AA`.
  Titel und Beispielbeschreibung sind für eine externe LaTeX-Bildunterschrift
  vorgesehen. Bei `\linewidth=15cm` bleibt die Schriftgröße mit folgendem
  Einbinden unverändert (Paket `graphicx` erforderlich):

  ```latex
  \includegraphics[width=\linewidth]{wisdom_delta_t_example.pdf}
  ```

Alle 15.167 vorbereiteten Fenster werden rein deskriptiv berücksichtigt.
Der bisherige Split enthält Fenster derselben Aufnahmen in mehreren
Teilmengen; er ist kein personen- oder aufnahmegetrennter Split.
Personenlabels sind für diese Aufnahmen nicht verlässlich zugeordnet.

Quellen: `data/processed/wisdom/original_code_50x50/manifest.json`,
die dortigen Provenienzdateien und Trainingsarrays sowie
`results/wisdom/timestamp_audit/audit.json`. Die Zeitquelle ist der lokale
Empfangszähler `local_timestamp` in Mikrosekunden, keine UTC-Zeit.
Die dokumentierte Genauigkeitsbedingung am Aufnahmegerät wurde nicht verifiziert.

Kennzahlen und Beispiel-ID: [description_statistics.json](description_statistics.json).
Reproduktion aus dem Projektverzeichnis:

```bash
.venv/bin/python scripts/plot_wisdom_dataset_description.py
```

Ausschließlich PDF-Ausgabe, keine PNGs oder Rastervorschauen.
