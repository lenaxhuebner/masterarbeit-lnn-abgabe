# GJWiFi-Paketverlustabbildungen

- `packet_loss_robustness_overview.pdf`: Macro-F1 und Änderung gegenüber
  der Bedingung ohne zusätzliche Verluste für Zufalls- und Burst-Verluste.
- `packet_loss_paired_cfc_advantage.pdf`: gepaarte CfC-LSTM-Unterschiede
  je Testperson und Mittelwert über Personen.

Beide PDFs sind exakt 15 cm breit. Computer Modern Roman in 12 pt für
Titel, Legenden, Achsenbeschriftungen und Achsenzahlen; Schrift eingebettet.
Höhen 11,5 cm beziehungsweise 8 cm. Gemeinsame Legenden und ausgedünnte
x-Achsenbeschriftungen sowie gemeinsame y-Skalen je Zeile und kleinere
Spaltenabstände schaffen horizontalen Platz bei unveränderter Schriftgröße.
Keine PNGs. Keine Änderung der zugrunde liegenden Kennzahlen.

Erstellt mit `scripts/plot_gjwifi_packet_loss.py` aus
`results/gjwifi/packet_loss/e1_t04_seed1/packet_loss_subjects.csv`.
Die Schriften werden direkt durch Matplotlib eingebettet; kein pdfLaTeX-
oder `ae`-Aufruf. Einbindung in LaTeX mit `width=15cm` erhält die Schriftgröße.

## Separate obere Zeile

`packet_loss_robustness_absolute.pdf` zeigt ausschließlich die beiden oberen
Teilgrafiken der Übersicht (absoluter Macro-F1 bei Zufalls-/Burst-Verlust),
begrenzt auf 0 bis 50 % entfernte Pakete.
Keine Gesamtüberschrift; die Verlustarten bleiben als Teilgrafiktitel sichtbar.
LSTM: KIT-Royalblue `#002D4C`, CfC: `#CC6600`. Gleiche Mittelwerte
und Streuungsbereiche wie in der ursprünglichen Übersicht. Format 15 × 6,3 cm,
Computer Modern Roman mit 12 TeX-pt. Die ursprünglichen PDFs bleiben erhalten.
Plotdaten und Quellenhash: `packet_loss_robustness_absolute_provenance.json`.

Erzeugung nur dieser neuen PDF:

```sh
.venv/bin/python scripts/plot_gjwifi_packet_loss.py --absolute-only
```
