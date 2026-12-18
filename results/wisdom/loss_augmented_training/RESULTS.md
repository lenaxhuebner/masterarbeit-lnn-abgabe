# CfC mit Paketverlusten im Training

Neue Läufe abgeschlossen: 6/6. Status und automatische Auswertung: [status.json](status.json).

Echte gegen konstante Sekundenabstände, Seeds1–3. Gleiche Initialisierung und gepaarte Paketauswahl/Reihenfolge pro Seed. 50-Paket-Ausgangsfenster mit0/10/30/50/70 % zufälligen oder zusammenhängenden Verlusten, ohne Auffüllen. CfC70→35, Mittelwert, Adam0,0003, Batch8, maximal100 Epochen. Modellwahl anhand einer festen gemischten Verlust-Validierung mit Masken-Seed202. Immer beste Gewichte wiederhergestellt, auch bei100 Epochen.

| Zeitmodus | Seed | Epochen | Bestepoche | Gemischte Validierung | Vollständige Validierung |
|---|---:|---:|---:|---:|---:|
| measured | 1 | 87 | 77 | 93.77 % | 94.58 % |
| constant | 1 | 53 | 43 | 92.89 % | 91.72 % |
| measured | 2 | 37 | 27 | 92.01 % | 91.87 % |
| constant | 2 | 37 | 27 | 91.79 % | 91.72 % |
| measured | 3 | 64 | 54 | 93.11 % | 93.63 % |
| constant | 3 | 64 | 54 | 92.60 % | 93.04 % |

[Ausschließlich auf Validierung: Paketverlust-Auswertung](evaluation/RESULTS.md). Die bisherigen Modelle wurden auf sauberer Validierung ausgewählt, die neuen auf einer festgelegten Verlustmischung; ein Vergleich mit diesen Referenzen ändert auch das Auswahlkriterium. Primärvergleich ist die gepaarte neue Zeit-Ablation. Keine Testauswertung.
