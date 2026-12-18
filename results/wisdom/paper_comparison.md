# Vergleich des ersten WISDOM-Laufs mit dem Paper

## Ergebnis

Unser unkomprimiertes `har_rnn_70_35` erreicht **94,0013 % Test-Accuracy**
und **93,9335 % Macro-F1** auf 1.517 Testfenstern, Seed1.
Die Vorhersagen wurden unabhängig gegen die gespeicherten Kennzahlen geprüft.

Das Journalpaper beschreibt in Abschnitt 3.3 für größere unkomprimierte
LSTMs ein Plateau von ungefähr 95 % Accuracy. In Abbildung 5, Seite 7,
liegt der RNN-Punkt bei ungefähr 50K Parametern visuell bei rund **94 %**.
Dieser Punkt wurde als grober Diagrammwert abgelesen, nicht als exakter
Tabellenwert oder eindeutig identifiziertes `har_rnn_70_35`-Ergebnis.

| Vergleich | Paper | Unser Lauf |
|---|---|---|
| Modellfamilie | unkomprimiertes LSTM/RNN | unkomprimiertes LSTM 70 → 35 |
| Modellgröße | Diagrammpunkt ungefähr 50K | 49.136 Parameter |
| Accuracy, Diagramm | ungefähr 94 %, visuell abgelesen | 94,0013 %, gemessen |
| Accuracy, Textzusammenfassung | ungefähr 95 % für größere LSTMs | rund 1 Prozentpunkt darunter |
| Macro-F1 | in Abschnitt 3.3/Fig. 5 nicht angegeben | 93,9335 % |

Unser Ergebnis liegt damit in derselben Größenordnung wie der relevante
Diagrammpunkt. Die Differenz zu der gerundeten Textangabe beträgt rund
einen Prozentpunkt; sie ist keine exakte Differenz zwischen identischen
Versuchen und kein statistischer Nachweis einer Leistungsabweichung.

Quelle: Lenka und Chakraborty, *WISDOM: A framework for scaling on-device
Wi-Fi sensing solutions*, Ad Hoc Networks 178 (2025), 103915,
Abschnitt 3.2–3.3 und Abbildung 5.
https://cse.iitm.ac.in/~ayon/files/chakraborty_wisdom_adhoc25.pdf

## Vergleichbarkeit

- Paper-Eingaben: 100 Pakete × 48 Unterträger. Unser Lauf verwendet die
  tatsächlich veröffentlichte Verarbeitung mit 50 × 50; deshalb keine
  identische Reproduktion der beschriebenen Paper-Eingaben.
- Das Paper beschreibt Aufnahmen an vier Orten. Der öffentliche Trainingscode
  wählt 18 Dateien aus drei Orten (Lab, Corridor, Parking), denen unser Lauf
  unverändert folgt. Die exakte Auswahl der Paper-Testfenster ist nicht belegt.
- Der Originalcode erzeugt einen zufälligen Fenstersplit; unser Test ist
  fensterdisjunkt, enthält aber Aufnahmen aus Training/Validierung. Keine
  Aussage über unbekannte Personen und kein LOSO-Ergebnis daraus ableiten.
- Unser Lauf verwendet TF2.15.1/Keras2.15.0 und einen expliziten Seed1.
  Geprüfte Autorenmodelle enthalten Keras2.13.1-Metadaten; der Originalcode
  setzt keinen Initialisierungsseed. Ein einzelner Lauf erlaubt keine Aussage
  über die Streuung zwischen Initialisierungen.
- Die Energie-, RAM- und Inferenzratenkurven des Papers betreffen die
  Gerätebenchmarks. Unsere GPU-Trainingsdauer von 152,88 s ist keine
  vergleichbare Inferenz- oder Energiemessung auf dem ESP32.

## Nachweise unseres Laufs

- [Kennzahlen](runs/har_rnn_70_35_original_seed1/metrics.json)
- [Laufkonfiguration](runs/har_rnn_70_35_original_seed1/config.json)
- [Ergebnisprüfung](runs/har_rnn_70_35_original_seed1/verification.json)
- [Paper-/Code-/Artefaktzuordnung](../dataset_search/after_wimans/round3/WISDOM/assignment_20261021/README.md)

Zulässige Beschreibung: Der erste eigene Lauf nach der öffentlichen
Code-/Artefaktpipeline erreicht 94,00 % Accuracy und damit eine ähnliche
Leistung wie die RNN-Kurve des Papers bei ungefähr 50K Parametern.
Die dokumentierten Protokollabweichungen verhindern eine Zusage identischer
Paper-Reproduktion.
