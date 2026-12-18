# Vorzeichen der Amplitudenänderung: echter gegen konstanten CfC-Zeitabstand

Der Vorzeichenansatz wurde nach diesem Versuch nicht weiterverfolgt. Resultate und Code bleiben zur Dokumentation erhalten.
Stattdessen wird die frühere sequenzweise Z-Normierung mit weiteren Seeds
unter `../normalization_confirmation_target1` wiederholt.

Zwei neue CfC-Trainings, Zielperson1, Seed10,50 PT-/200 FT-Epochen,
Mean Pooling. Einziger Unterschied: echte direkte Zell-Zeitabstände oder
konstanter Mittelwert positiver Intervalle des Quelltrainings. Erster und
gepaddeter Abstand bleiben0.

## Vorab festgelegte Amplitudentransformation

Aus den offiziellen117 Amplitudenmerkmalen (Spalten19:136, nullbasiert)
wird je Subcarrier `sign(A_t-A_previous)` gebildet. Positive Änderung wird+1,
negative-1, exakt null bleibt0. Der erste gültige Vektor ist0. Keine
Rauschschwelle, keine nachträgliche Schwellenoptimierung, keine Z-Normierung
und keine Division durch Zeit. Als118. Eingangsmerkmal bleibt derselbe
Nullkanal wie im vorherigen Differenzvergleich erhalten.

Keine RSSI-, Phasen-, Amplitudenpegel-, Änderungsgrößen- oder16-Zeitmerkmale.
Aktivitätslabels, Sample-IDs, Paketanzahl, native Zeitstempel und Splits
bleiben erhalten. Kein zusätzlicher Paketverlust. Padding ist-1 außerhalb
gültiger Sequenzlängen; ein echtes negatives Vorzeichen wird ausdrücklich
nicht als Padding interpretiert. Diese Transformation beeinflusst nur die
Signalrepräsentation, nicht die Aufgabenlabels.

## Training

Identische Architektur und Initialisierung:118->128->64 Paket-MLP,
CfC64, Backbone128, Mean Pooling, ursprüngliche Projektion und Klassifikator.
PT lr0,0001/WeightDecay0,001. FT MLP lr0,003, CfC lr0,0009,
WeightDecay0,001, Replay600; Projektion und Klassifikator eingefroren.
Quelle4710train/543val, Ziel240train/60val/1057test, exakt frühere Sample-IDs.
Auswahl nach minimalem Quell- bzw. Zielvalidierungsverlust, Test erst danach.

Nach beiden Trainings werden die vollständigen Initialgewichte einschließlich
der rekurrenten Zelle, gemeinsamen Anfangsgewichte, Split-Hashes, Merkmale,
Parameterzahl und Hyperparameter erneut auf Gleichheit geprüft. Der erste
Lauf prüft außerdem den gemeinsamen Initialhash gegen den früheren
Differenz-CfC mit derselben Eingabedimension.

## Ausführung

```bash
cat results/nfs_fi/sign_differences_target1_seed10/queue_status.json
tail -f results/nfs_fi/sign_differences_target1_seed10/cfc_real.log
tail -f results/nfs_fi/sign_differences_target1_seed10/cfc_constant.log
```

Queue: `scripts/queue_nfsfi_sign_differences.py`. `comparison.json` wird
nach jedem vollständigen Lauf aktualisiert und enthält abschließend echte
minus konstante Testaccuracy/Macro-F1. `STOP_AFTER_CURRENT` verhindert den
nächsten Start. Keine vorherigen Ergebnisse überschrieben, keine Downloads.

`preflight.json`: exakte ternäre Ausgabe, Nullvektor am Anfang, Beibehaltung
negativer gültiger Schritte und Padding, gleiche Eingaben bei beiden
Zeitvarianten, Unabhängigkeit von Labels/Fremdmerkmalen, positive affine
Invarianz der Vorzeichen, unveränderte Zeit/Längen und endliche Gradienten.

Grenzen: explorativer wiederholt betrachteter Test, eine Person/ein Seed,
beibehaltene offizielle Vorverarbeitung. Vorzeichen können kleine Messfehler
verstärken und behalten Muster/Reihenfolge zwischen Subcarriern. Die Nutzung
echter Zeit oder eine größere Ergebnisdifferenz wird nicht garantiert.
Die Kontrollhypothese und Schwelle werden vor Kenntnis der neuen Ergebnisse
festgelegt; dies ist keine bestätigende allgemeine Aussage über HAR.
