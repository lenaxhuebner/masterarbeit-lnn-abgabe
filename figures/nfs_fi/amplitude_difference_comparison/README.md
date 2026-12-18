# Amplitude und Amplitudendifferenz

[Vergleich als PDF](amplitude_vs_difference_traces.pdf)

Fünf Aktivitäten von Zielperson 1: Push/Pull, Sweeping, Drawing Circle,
Zig/Zag und Phone Typing. Dieselben Validierungsaufnahmen und Subcarrier
104, 105 und 113 wie in der kompakten Vorher-Nachher-Normalisierungsabbildung.
Aktivitätsnamen links gelten für beide Spalten.

Links veröffentlichte, domänenweise skalierte Amplituden ohne zusätzlichen
Z-Score; Mitte exakt die im Experiment verwendeten Differenzen aufeinander-
folgender Pakete mit echten Zeitabständen. Rechts dieselben Differenzwerte
wie in der Mitte, auf der konstanten Zeitachse mit ca. 23,02 ms pro Schritt.
Der konstante Wert stammt aus positiven Quelltrainingsabständen, wie im
Experiment. Keine erneute Differenzbildung oder Interpolation in der rechten
Spalte. Gesamtdauern können daher abweichen. Der erste Differenzvektor ist
null. Keine Division durch den Zeitabstand. Die Differenz wird beim Zeitpunkt
des späteren Pakets gezeichnet. Gleiche Paketanzahl und Reihenfolge, keine
Neuabtastung oder zusätzliche Glättung. Linien verbinden Punkte. Der
zusätzliche Nullkanal der Modelle wird nicht gezeigt.

Je Spalte feste y-Grenzen über alle fünf Aktivitäten; für Vergleichbarkeit
aus allen zehn bisherigen Referenzbeispielen bestimmt. Die rechte Achse
ist symmetrisch um null und für beide Differenzspalten identisch. Die linke
Amplitudenspalte besitzt eine eigene y-Skala. Gemeinsame x-Grenzen,
auf die fünf gezeigten Aktivitäten und deren konstante Zeitachsen begrenzt,
damit die Kurven den verfügbaren Platz besser ausnutzen.
Einzelbeispiele belegen keine allgemeine Trennbarkeit von Aktivitäten.

Eine Seite, 16 x 13,5 cm, Computer Modern Roman in 12 pt, ausschließlich PDF.
Skript: `scripts/plot_nfsfi_amplitude_difference_comparison.py`.
Provenienz: `results/nfs_fi/amplitude_difference_comparison/manifest.json`.
