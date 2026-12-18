# Amplitudendifferenzen: Zeitinformation kontrolliert vergleichen

## Ergänzender konstanter CfC

Nach den drei ursprünglichen Läufen wurde ein vierter beauftragt:
`cfc_constant`, identisch zu `cfc_real`, aber während des gesamten Trainings
und Tests mit konstantem direktem Zell-Zeitabstand. Die Konstante ist der
Mittelwert positiver Intervalle des Quelltrainings (ca.23,023ms); erster
und gepaddeter Abstand bleiben0. Die117 Differenzen und der Nullkanal sind
exakt identisch. Keine variable Zeitinformation im Eingabevektor.

Ausführung: `scripts/run_nfsfi_difference_constant_control.py`.50 PT-/200
FT-Epochen, gleicher Seed10, identische Initialisierung, Batchreihenfolge,
Hyperparameter, Splits und Auswahlkriterien. Die Übereinstimmung der
Konfigurationsfelder/Hashes wird nach dem Lauf erneut geprüft.
`constant_control_preflight.json` prüft gleiche Eingabesignale und die
trainingsdatenbasierte Zeitkonstante. `constant_control_protocol.json`
dokumentiert die Ergänzung, ohne das ursprüngliche Protokoll zu überschreiben.

Die ursprüngliche Zusammenfassung bleibt als `comparison_initial_three.json`
erhalten. Nach Abschluss enthält `comparison.json` vier Bedingungen und die
Differenz CfC echt minus konstant. Die GRU mit zusätzlichem Zeitkanal ist
weiterhin eine separat ausgewiesene Zusatzkontrolle.

```bash
tail -f results/nfs_fi/amplitude_differences_target1_seed10/cfc_constant.log
```

## Ursprünglicher Dreiervergleich

Zielperson1, Trainingsseed10, drei neue Läufe:

1. GRU mit117 Amplitudendifferenzen und einem Nullkanal.
2. GRU mit denselben117 Differenzen plus echtem Zeitabstand als118. Eingangsmerkmal.
3. CfC mit denselben117 Differenzen und Nullkanal, zusätzlich echtem direktem
   Zeitabstand für die rekurrente Zelle.

## Transformation

Aus den offiziellen Amplituden des konjugierten CSI-Stromprodukts
(Spalten19:136, nullbasiert) wird je Subcarrier die Differenz zum vorherigen
Paket gebildet. Der erste gültige Differenzvektor ist null. Keine Division
durch delta_t, keine zusätzliche Z-Normierung, keine RSSI-/Phasen- oder
Sinus-/Kosinus-Zeitmerkmale. Labels, Paketanzahl, Sample-IDs und Zeitstempel
bleiben unverändert. Padding bleibt -1, Zeitpadding0. Keine Paketverluste
werden für diesen Versuch hinzugefügt.

Die Differenzen entfernen additive Pegeloffsets, aber nicht generell
amplitudenabhängige Skalierungen, Formmerkmale oder Sequenzlängeninformation.
Eine Zeitnutzung oder ein CfC-Vorsprung wird dadurch nicht garantiert.

Der zusätzliche Kanal ist bei GRU ohne Zeit und CfC exakt null und bei GRU
mit Zeit der native Paketabstand in Sekunden, erster Abstand0. Damit haben
alle Modelle dieselbe Eingabedimension118 und exakt dieselben initialen
MLP-/Projektions-/Klassifikatorgewichte. GRU mit/ohne Zeit hat identische
Parameterzahlen und Trainingshyperparameter. CfC erhält gleichwertige
Zeitinformation über einen anderen Zugang. Der CfC unterscheidet sich
zusätzlich durch Zellgleichung und gewählte PT-Hyperparameter.

## Training und Auswahl

Mean Pooling, Hidden64, CfC-Backbone128, Eingabe-MLP118->128->64.
GRU51.914, CfC76.490 Parameter.50 PT-/200 FT-Epochen, keine Erhöhung.
PT: beide GRUs lr0,001/WeightDecay0,01; CfC lr0,0001/WeightDecay0,001.
FT unverändert MLP lr0,003, rekurrente Zelle lr0,0009, WeightDecay0,001,
Replay600, Projektion/Klassifikator eingefroren.

Exakte frühere Splits: Quelltraining4710/Validierung543;
Zieltraining240/Validierung60/Test1057. Auswahl des PT-Checkpoints nach
minimalem Quellvalidierungsverlust, FT nach minimalem Zielvalidierungsverlust.
Test erst nach Auswahl, keine Test-Abbruchschwelle.

Die Initialgewichte und Split-Hashes werden nach allen Läufen verglichen.
`preflight.json`: korrekte Differenzen, erster Vektor null, Rekonstruktion
der ursprünglichen relativen Amplituden durch Aufsummieren, unveränderte
Zeiten, Padding-/Label-/Fremdmerkmalunabhängigkeit, Offsetinvarianz,
gleiche Amplituden bei Zeitvarianten und endliche Forward-/Backward-Pfade.

## Fortschritt

```bash
cat results/nfs_fi/amplitude_differences_target1_seed10/queue_status.json
tail -f results/nfs_fi/amplitude_differences_target1_seed10/gru_no_time.log
tail -f results/nfs_fi/amplitude_differences_target1_seed10/gru_with_time.log
tail -f results/nfs_fi/amplitude_differences_target1_seed10/cfc_real.log
```

Queue: `scripts/queue_nfsfi_amplitude_differences.py`. Zusammenfassung in
`comparison.json`; Konfiguration, History, Vorhersagen und ausgewählte
PT-/FT-Checkpoints pro Modell. `STOP_AFTER_CURRENT` verhindert weitere Starts.
Keine alten Resultate überschrieben, keine neuen Daten heruntergeladen.

Grenzen: eine Zielperson/ein Seed, explorativ bereits betrachteter Test,
offizielle Domain-Skalierung vor dem Split beibehalten. Differenzen entfernen
deren Offset, nicht deren Skalierung. Vergleich mit früheren370-Merkmal- oder
z-normierten117-Merkmal-Modellen ist kein isolierter Effekt einzelner Faktoren.
