# WISDOM: Ergebnisgrafiken

Alle drei Abbildungen zeigen ausschließlich Validierungsergebnisse auf dem
bekannten Fenstersplit. Aufnahmen sind in mehreren Splits vertreten; keine
Prüfung auf unbekannten Personen. Die Streuung beschreibt Trainingszufall,
nicht verschiedene Datenaufteilungen. Keine neuen Trainingsläufe.

- `wisdom_model_input_comparison.pdf`: NFS-Fi-Modellaufbau auf ursprünglichen
  Amplituden, fensterweise standardisierten Amplituden und Amplitudendifferenzen.
  Drei Symbole zeigen Seeds 1–3, Raute und Fehlerbalken Mittelwert und
  Stichprobenstandardabweichung. Alle Teilgrafiken haben dieselbe x-Skala.
- `wisdom_paired_time_effect.pdf`: Gepaarte Macro-F1-Differenz des CfC mit echten
  minus konstanten Zeitabständen je Seed und Eingabe. Positive Werte sprechen
  für echte Abstände. Fehlerbalken: Stichprobenstandardabweichung der drei
  gepaarten Differenzen, kein Konfidenzintervall oder Signifikanztest.
- `wisdom_packet_loss_training.pdf`: Zweischichtiger CfC-Aufbau (70→35,
  Zustandsmittelwert) mit ursprünglichen 50×50-Amplituden. Separat mit echten
  bzw. konstanten Sekundenabständen trainierte Modelle, jeweils mit und ohne
  Verlusttraining; kein Austausch der Zeiten bei festen Gewichten. Linien:
  Mittelwerte, Flächen: ± eine Stichprobenstandardabweichung über drei
  Trainingsseeds nach Mittelung der drei Verlustmasken je Seed. Erstes und
  letztes Paket bleiben erhalten. Ohne Verlust wird dieselbe Referenz in
  beiden Teilgrafiken dargestellt. Das Verlusttraining verwendet außerdem
  eine gemischte Verlustvalidierung zur Checkpointauswahl, die Referenz saubere
  Fenster. Dieser Vergleich ändert somit auch das Auswahlkriterium.

Die Paketverlustgrafik und die beiden anderen Abbildungen verwenden verschiedene
Modellaufbauten und dürfen nicht als ein gemeinsamer Architekturvergleich gelesen
werden. Alle Werte stammen aus gespeicherten JSON-Berichten, siehe
`provenance.json` für Quellen und SHA256-Prüfsummen.

Format: ausschließlich Vektor-PDF, Seitenbreite exakt 15 cm; Computer Modern
Roman mit 12 TeX-pt. Keine Skalierung über die vorgesehene LaTeX-Textbreite hinaus.
Einbindung beispielsweise mit `\includegraphics[width=\linewidth]{...}` bei
einer `\linewidth` von 15 cm. Höhen: 14 cm, 5,8 cm und 9,5 cm.

Reproduktion vom Projektverzeichnis:

```sh
MPLCONFIGDIR=/tmp/wisdom_matplotlib .venv/bin/python scripts/plot_wisdom_experiment_summary.py
```
