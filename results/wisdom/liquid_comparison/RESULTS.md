# Abgeschlossener WISDOM-Modellvergleich

Alle vier Modelle wurden mit Seed1 auf identischen 100 × 48-Fenstern
trainiert. Test: dieselben 758 Fenster und dieselbe Reihenfolge.

| Modell | Test-Accuracy | Macro-F1 | Epochen | Ausgewertete Epoche |
|---|---:|---:|---:|---:|
| LSTM 70→35 | 95.12 % | 95.24 % | 79 | 69 |
| CfC 70→35 | 71.11 % | 69.97 % | 17 | 7 |
| CfC-NCP 70 | 71.50 % | 67.76 % | 33 | 23 |
| LTC 70→35 | 91.03 % | 91.14 % | 82 | 72 |

Die gespeicherten Vorhersagen wurden unabhängig in Accuracy, Macro-F1 und
Konfusionsmatrizen umgerechnet. Das Datenmanifest und die Testlabels stimmen
für alle Modelle exakt überein. CfC-NCP- und LTC-Modellexporte wurden durch
erneutes Laden und Abgleich mit vorhandenen Vorhersagen geprüft.

Dies ist ein erster direkter Vergleich ohne eigene Hyperparameterabstimmung.
Parameterzahlen und Architekturen unterscheiden sich; zeitbewusste Modelle
erhalten zusätzlich echte Paketabstände. Kein LOSO- oder Mehr-Seed-Ergebnis.

[Versuchsprotokoll](README.md), [Vergleich als JSON](comparison.json),
[Vergleich als CSV](comparison.csv).
