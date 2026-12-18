# EHUNAM-Ergebnisse

Neue EHUNAM-Laeufe schreiben ihre Metriken, Zusammenfassungen und Checkpoints
in diesen Ordner. Ergebnisse des synthetischen Datensatzes liegen getrennt
unter `results/toy/`.

## Stand des LOSO-Modellvergleichs

Die [gespeicherte Abbildung](../../figures/ehunam/loso_model_comparison/ehunam_loso_model_comparison.pdf)
zeigt LSTM, CfC und CfC-AutoNCP. Ihre [Provenienzdatei](../../figures/ehunam/loso_model_comparison/ehunam_loso_model_comparison_provenance.json)
hält den Datenstand bei der Erstellung fest.

Für den geplanten LTC-Vergleich auf den Testpersonen A, D und F fehlt bei der
Prüfung am 16. Dezember 2026 nur noch Testperson F mit Seed 3. Das
[Auswertungsskript](../../scripts/plot_ehunam_loso_model_comparison.py) nimmt
LTC erst auf, wenn für alle drei vorgesehenen Testpersonen Ergebnisse aus
allen drei Seeds vorliegen.
