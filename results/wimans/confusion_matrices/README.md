# WiMANS-Konfusionsmatrizen mit Abwesenheit

Alle Modelle wurden auf denselben 377 Testaufnahmen neu ausgewertet,
je sechs feste Personenpositionen: 2.262 Positionen, davon 982 anwesend
und 1.280 abwesend. Identität bleibt bei der Bewertung erhalten: Eine
Aktivität bei der falschen Person ist ein Fehler.

- `pooled_lstm`: zehn gespeicherte Paper-Reproduktionsmodelle, Seeds 39–48.
- `native_lstm`: zehn fertige native LSTM-Modelle, Seeds 39–48.
- `native_cfc_partial`: nur Seed 39, bestes Modell aus Epoche 35 des später
  in Epoche 153 abgebrochenen Laufs. Keine vollständige CfC-Seedserie.

Die originale Auswertung bleibt erhalten: Sigmoid > 0,5, neun unabhängige
Aktivitätsausgaben je Person. Kein positives Label wird als Abwesenheit
dargestellt, genau ein positives Label als entsprechende Aktivität,
mehrere positive Labels als separate Fehlervorhersagespalte. Es wird kein
Argmax erzwungen. „Ruhe“ bezeichnet eine anwesende Person ohne Bewegung.

Deshalb hat die Konfusionsmatrix zehn tatsächliche Klassen und elf
Vorhersagespalten. Die Summe ihrer zehn korrekten Diagonalzellen entspricht
exakt der originalen personenweisen Exact-Match-Accuracy.
Die erneute Auswertung aller nativen LSTM-Checkpoints reproduziert die
gespeicherten Bestwerte. Die gepoolte mittlere Accuracy entspricht ebenfalls
dem zuvor gespeicherten Ergebnis.

PDF unter `figures/wimans/confusion_matrices/` (für WiMANS keine zusätzlichen PNG-Dateien erzeugen):

- `*_with_absence`: Zeilenanteile einschließlich Abwesenheit.
- `presence_comparison`: getrennte binäre Anwesenheitserkennung.

Die redundanten `present_only`-Abbildungen werden nicht mehr erzeugt.
Kennzahlen für tatsächlich anwesende Personen bleiben erhalten.

CSV-Zählwerte summieren über die Seeds; das sind dieselben Testpersonen-
Fensterpositionen wiederholt und keine zusätzlichen unabhängigen Beispiele.
Prozentmatrizen sind zeilenweise normalisiert. `metrics.json` enthält die
Seedwerte und Mittelwerte sowie Precision/Recall/F1 je Aktivität für echte
Anwesende. `predictions.npz` enthält Ground Truth, Schwellenentscheidungen,
Aufnahmenamen und Seeds. `summary.json` fasst die Varianten zusammen.

Die Modelle wurden wie zuvor anhand der besten Test-Accuracy ausgewählt;
diese Analyse ist keine neue unabhängige Testauswertung.

Ausführen:

```bash
TORCHINDUCTOR_CACHE_DIR=/tmp/wimans-native-cfc-inductor data/processed/wimans/env/bin/python scripts/evaluate_wimans_confusions.py
MPLCONFIGDIR=/tmp/wimans-matplotlib .venv/bin/python scripts/plot_wimans_confusions.py
```

## Ergänzte F1-Auswertung

Macro-, Micro- und gewichteter F1 über die neun ursprünglichen Aktivitätsausgaben an allen Personenpositionen: [Übersicht](../f1_scores/summary.csv), [Definitionen](../f1_scores/README.md), [Klassenwerte je Seed](../f1_scores/per_class.csv). Falsch vorhergesagte Aktivitäten bei Abwesenheit zählen mit; es wird keine zusätzliche Abwesenheitsklasse für diesen Aktivitäts-F1 eingeführt. Vorhandene `present_macro_f1`-Werte haben einen anderen Auswertungsumfang.
