# GJWiFi: Zeitkontrolle der vorhandenen CfC-Modelle

Kein neues Training. Zehn E1-LOSO-Checkpoints, Trainings-Seed1,
unveränderte Amplituden, Normalisierung, Paketreihenfolge und Verlustmasken.
Geprüft werden drei Zeitbedingungen auf jedem identischen Batch:

1. Native Zeitabstände einschließlich künstlicher Verlustlücken.
2. Konstanter Zeitabstand: Mittelwert positiver Intervalle der jeweiligen
   Quell-/Fold-Trainingsaufnahmen, über die durch Fenster abgedeckten Bereiche.
   Kein Wert aus Testaufnahmen. Derselbe Wert für alle Testfenster und
   Verluststufen des Folds. Gesamtdauer darf sich verändern.
3. Vertauschte Zeitabstände: deterministische Permutation der positiven
   erhaltenen Intervalle innerhalb jedes Testfensters nach Paketentfernung.
   Intervallverteilung und Gesamtdauer bleiben erhalten; ihre Zuordnung zu
   den Amplitudenänderungen wird verändert. Eine Permutation pro Fenster
   und Verlustbedingung, mit aus IDs/Bedingung abgeleitetem Zufallsseed.

Erster Zeitabstand und Padding bleiben null. Kein Resampling/Interpolieren.
Zeitmodifikationen finden erst auf delta_times statt; die Amplituden werden
nicht verändert. Zufalls- und Burst-Verluste mit Burstlänge8, Raten0–50Prozent
in10-Prozent-Schritten und fünf Masken pro positiver Stufe (Seeds1–5), wie im
vorhandenen Paketverlustexperiment. Sauberer Fall wird nur einmal berechnet
und für beide Verlusttypen berichtet. Kein Doppelzählen beim Mitteln.

Für jede native Bedingung müssen Accuracy und Macro-F1 die vorhandene
Auswertung reproduzieren. Zusätzlich zu den Kennzahlen werden geänderte
Klassenentscheidungen und mittlere absolute Wahrscheinlichkeitsänderungen
gegenüber der nativen Bedingung erfasst. Vorhersagen, Wahrscheinlichkeiten,
Labels und IDs werden als NPZ gespeichert.

`summary.json`/`summary.csv`: erst Verlustmasken je Person mitteln, dann zehn
Personen gleich gewichten; Streuung über Testpersonen ist keine Trainings-
Seed-Streuung. `metrics.csv`: Einzelbedingungen. `subject_*_clock.json`:
Trainingsmittelwerte. `protocol.json` und `source_snapshot/`: Quellen und
Prüfsummen. 1.560 Kennzahlenzeilen einschließlich der drei Zeitbedingungen
und sauberer Ergebnisse für beide Verlusttypen.

Interpretation: Nur Testzeitintervention an nativ trainierten Modellen,
kein Vergleich separat unter konstanten/vertauschten Zeiten trainierter
Modelle. Sensitivität gegenüber Zeiten ist nicht gleich Nutzen. Ähnliche
Accuracy kann trotz veränderter Vorhersagen auftreten. Ein Trainings-Seed,
bekannte explorative Tests. Ungültige Originalzeitachsen sind in der
bestehenden Datenpipeline rekonstruiert; diese Kontrolle verändert die
tatsächlich im bisherigen Modell verwendeten Zeitangaben.

```bash
tail -f results/gjwifi/time_controls/e1_t04_seed1/evaluation.log
```

Status in `status.json`. `STOP_AFTER_CURRENT` stoppt zwischen Bedingungen.
GPU-Auswertung mit PyTorch-Limit28Prozent; mindestens2GiB frei beim Start,
1GiB freie Festplattenreserve. Keine Abbildungen oder PNGs erzeugt.
