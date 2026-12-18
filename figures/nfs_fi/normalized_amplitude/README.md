# Normalisierte Amplituden pro Aktivität

- [Zeitverläufe von drei Subcarriern](normalized_activity_traces.pdf)
- [Alle 117 Subcarrier als Heatmaps](normalized_activity_heatmaps.pdf)

Je Aktivität dieselbe einzelne Validierungsaufnahme von Zielperson 1 wie in den bisherigen Amplitudenabbildungen. Subcarrier 104, 105 und 113 wurden zuvor anhand der Quelltrainingsdaten ausgewählt und unverändert übernommen. Keine Testaufnahmen.

Die Normalisierung entspricht exakt dem Experiment: pro Aufnahme und Subcarrier wird der Mittelwert abgezogen und durch die Populationsstandardabweichung geteilt. Padding wird ausgeschlossen. **Es erfolgt keine Normalisierung anhand der Aktivitätsklasse.** Mittelwert und Standardabweichung liegen für jeden dargestellten Subcarrier bei 0 bzw. 1.

Die x-Achse nutzt gemessene Paketankunftszeiten. Linien verbinden Messpunkte. Heatmap-Zellgrenzen liegen zwischen den Paketzeitpunkten; keine zeitliche Neuabtastung. Einheitliche Farbskala über alle Aktivitäten ohne abgeschnittene Extremwerte. Die normalisierte Amplitude ist dimensionslos.

PDF-Breite 16 cm, Computer Modern Roman, 12 pt. Beispiel-IDs und Normalisierungsprüfung: results/nfs_fi/normalized_amplitude_visualization/manifest.json. Einzelbeispiele belegen keine allgemeine Trennbarkeit der Klassen.

## Direkter Vorher-Nachher-Vergleich

- [Drei Subcarrier: vorher und nach Z-Score](amplitude_before_after_traces.pdf)
- [Alle 117 Subcarrier: vorher und nach Z-Score](amplitude_before_after_heatmaps.pdf)

Die Linienabbildung zeigt die ersten fünf Aktivitäten (Push/Pull, Sweeping, Drawing Circle, Zig/Zag und Phone Typing) auf einer kompakten Seite von 16 x 13,5 cm mit Computer Modern Roman in 12 pt. Aktivitätsnamen links gelten für beide Spalten. Die Heatmap-PDF enthält weiterhin zwei Seiten mit jeweils fünf Aktivitäten. Links die veröffentlichten Amplituden ohne zusätzliche Normalisierung, rechts exakt dieselben Pakete nach Z-Score pro Aufnahme und Subcarrier. Links bleibt die ursprüngliche offizielle Skalierung erhalten; es sind keine unverarbeiteten CSI-Rohwerte. Gleiche Beispiele, Subcarrier, Farben der Linien und native Zeitachsen. Je Darstellung feste y- bzw. Farbskalen, weiterhin aus allen zehn Aktivitäten bestimmt; Vorher und Z-Score haben unterschiedliche Skalen. Keine Glättung und kein Abschneiden von Extremwerten.

Provenienz und numerischer Abgleich: results/nfs_fi/amplitude_normalization_comparison/manifest.json.
