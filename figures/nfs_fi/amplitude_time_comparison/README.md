# Amplitude mit echten und konstanten Paketabständen

- [Amplitude ohne zusätzlichen Z-Score](amplitude_native_vs_constant.pdf)
- [Amplitude nach Z-Score pro Aufnahme und Subcarrier](normalized_amplitude_native_vs_constant.pdf)

Die PDF ohne zusätzlichen Z-Score zeigt alle zehn Aktivitäten kompakt auf einer Seite (16 x 25 cm); Aktivitätsnamen links gelten für beide Spalten. Gemeinsame Achsenbeschriftungen und eine gemeinsame Legende vermeiden Wiederholungen. Die normalisierte PDF enthält weiterhin zwei Seiten mit je fünf Aktivitäten. Links gemessene Paketankunftszeiten, rechts konstante Abstände von ca. 23,02 ms. Der konstante Wert ist exakt derselbe wie im Trainingsvergleich für Zielperson 1 und stammt ausschließlich aus positiven Quelltrainingsintervallen.

Beide Spalten enthalten exakt dieselben Amplitudenwerte, Pakete und dieselbe Reihenfolge. Nur die Zeitkoordinaten ändern sich. Insbesondere wird die Dauer nicht künstlich gleichgesetzt: Bei konstantem Abstand ist sie (Paketanzahl minus 1) mal 23,02 ms. Keine Neuabtastung, Glättung oder neuen Messwerte; Linien verbinden Pakete. Gemeinsame Achsengrenzen für alle Aktivitäten und beide Spalten.

Dieselben Validierungsbeispiele der Zielperson 1 und Subcarrier 104, 105, 113 wie zuvor. Unveränderte veröffentlichte Amplituden behalten die offizielle Skalierung; es sind keine unverarbeiteten CSI-Rohwerte. Die zweite PDF nutzt exakt die zusätzliche experimentelle Normalisierung pro Aufnahme und Subcarrier. Keine Normalisierung pro Aktivitätsklasse.

Alle PDFs: Breite 16 cm, Computer Modern Roman 12 pt. Provenienz, Beispiel-IDs und Dauervergleich: results/nfs_fi/amplitude_time_comparison/manifest.json. Die Darstellung erklärt die Eingabekontrolle; sie belegt keinen Modellvorteil.
