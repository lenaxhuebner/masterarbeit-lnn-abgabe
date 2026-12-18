# Ein-Kandidaten- und Backbone-Kontrollen

Zielperson 1, Amplitudendifferenzen, Seeds 10/11/12; insgesamt zwölf neue
Trainings. Vorgegebener Faktor 1 ohne Lernratensuche: PT 0,0001; FT-Paket-MLP
0,003, FT-rekurrenter Teil 0,0009; Weight Decay jeweils 0,001.
50 Vortrainings- und 200 Anpassungsepochen, gleicher Split, Replay und
validierungsbasierte Checkpointwahl wie bei den bisherigen CfC-Kontrollen.
Alle Varianten verwenden Mean-Pooling, keine Zeit-Embeddings und keine
Verlustaugmentation. Erster Amplitudendifferenzvektor null; kein Teilen
durch den Zeitabstand; zusätzlicher Modell-Eingangskanal bleibt null.

| Variante | Backbone-Breite | Zustandsdimension | Gesamtparameter |
|---|---:|---:|---:|
| Ein Kandidat | 128 | 64 | 51.722 |
| Ein Kandidat, breiter Backbone | 256 | 64 | 76.426 |
| Ein Kandidat, ohne Backbone | 0 | 64 | 35.210 |
| Ein Kandidat, ohne Backbone, größerer Zustand | 0 | 184 | 76.610 |

Zwei Gate-Köpfe und der zweite Kandidatenkopf sind strukturell entfernt.
Mit Backbone: `h = tanh(ff1(B(concat(x,h_previous))))`.
Ohne Backbone: `h = tanh(W concat(x,h_previous) + b)`, also eine direkte
Tanh-Rekurrenz. Die echten Zeitabstände werden von diesen Zellen ignoriert.
Der Paket-Encoder bleibt 118->128->64; Zustandsprojektion H->32->32->10.
Die Baseline mit fester Mischung berechnet dagegen zwei trainierbare
Kandidaten und mittelt sie. Deren abgeschlossene Faktor-1-Ergebnisse stehen
unter `results/nfs_fi/cfc_fixed_mixture_factor1`.

Die Größenkontrollen nähern die Parameterzahl an den vollständigen CfC
(76.490) an. Backbone-Verbreiterung ist selbst eine Architekturänderung.
Bei der direkten Rekurrenz ist eine reine Backbone-Verbreiterung unmöglich;
der Ausgleich über 184 Zustände verändert zusätzlich Gedächtnisdimension
und Zustandsprojektion. Die 64-Zustands-Vergleiche sind daher wichtig,
um diese Einflüsse getrennt einzuordnen. Es ist kein perfekter kausaler
Ein-Faktor-Vergleich und kein Nachweis kontinuierlicher Zeitverarbeitung.

Geprüft vor Start: Gleichheit mit der beabsichtigten Zustandsformel,
Unabhängigkeit von veränderten Zeitabständen, unveränderte Vorhersagen bei
verändertem Padding, endliche Gradienten und strukturell entfernte Köpfe.
Initialgewichte bestehender GRU- und dichter CfC-Standardmodelle wurden gegen
den früheren Quelltext-Snapshot geprüft und sind unverändert.

`protocol.json` speichert Konfiguration und Quelltext-/Split-Prüfsummen.
`source_snapshot/` sichert die Skripte. `initialization/` enthält nur
untrainierte Referenzen zur Prüfung der Anfangsgewichte. Der größere Zustand
besitzt eine entsprechend andere Projektion. `summary.json` sammelt Ergebnisse
je Seed sowie Mittelwerte und Stichprobenstandardabweichungen. Testdaten
sind aus früheren explorativen Versuchen bekannt; Seeds teilen denselben Test.

Fortschritt:

```bash
tail -f results/nfs_fi/single_candidate_controls_factor1/queue.log
```

`queue_status.json` nennt den aktuellen Job und dessen Epochenprotokoll.
Sequenzielle Ausführung, 2 GiB Startschwelle für freien GPU-Speicher,
28 Prozent PyTorch-Speicherlimit, 1 GiB freie Plattenreserve.
`STOP_AFTER_CURRENT` stoppt zwischen Jobs.
Anfängliche Laufzeitschätzung etwa 1–1,5 Stunden, abhängig von GPU-Auslastung.
