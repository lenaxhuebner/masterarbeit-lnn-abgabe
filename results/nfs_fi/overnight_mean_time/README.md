# NFS-Fi-Nachtlauf: fünf Zielpersonen, drei Seeds und Zeitkontrollen

Nachträglich beauftragte Ergänzung: `../overnight_no_embedding` wartet auf
den Abschluss dieser Queue und führt danach sechs GRU/CfC-Läufe ohne die
16 Zeit-Embeddingmerkmale aus. Laufende Trainings bleiben unbeeinflusst.
Das Protokoll dieser ursprünglichen Queue bleibt unverändert.

## Regulärer Vergleich

Domains 1–5 werden nacheinander als Zielperson verwendet. Die übrigen vier
Domains dienen als Quelle. GRU und CfC verwenden Mean Pooling, Seed 10/11/12,
je 50 Vortrainings- und 200 Fine-Tuning-Epochen. Checkpoints ausschließlich
nach dem jeweiligen Validierungsverlust. Keine Abbruchschwelle im Test.

PT: GRU lr 0,001 / Weight Decay 0,01; CfC lr 0,0001 / Weight Decay 0,001.
Hidden State 64; CfC-Backbone 128. FT unverändert: MLP lr 0,003,
rekurrente Zelle lr 0,0009, Weight Decay 0,001, Replay 60 Beispiele/Klasse.
Projektion und Klassifikator werden beim FT eingefroren.

Die zwei vorhandenen Mean-Pooling-Läufe für Zielperson 1 und Seed 10 werden
nach Prüfung von Split, Seed, Hyperparametern und Epochenbudgets referenziert,
nicht neu trainiert. Insgesamt 30 reguläre Bedingungen, davon 28 neue Läufe.

## Fixierte Splits

Pro Zielperson eine Aufteilung, identisch für alle Modelle, Seeds und
Zeitvarianten. Zielperson 1 behält exakt die vorhandenen Sample-IDs und deren
Reihenfolge. Für weitere Personen: Splitseed 20261027 + Domain, Quellteilung
pro Domain/Klasse ungefähr 90/10. Replay ist eine Teilmenge des Quelltrainings.

Der Ziel-Anpassungspool umfasst bis zu 30 Beispiele/Klasse, ungefähr 80/20 in
Training/Validierung geteilt. Bei kleinen Klassen bleibt mindestens die Hälfte
aller Beispiele als Test erhalten. Domain 4 enthält insbesondere nur sechs
Beispiele für Klasse 2: zwei Anpassung, eines Validierung, drei Test. Dieser
Fold hat damit geringe Aussagekraft für diese Klasse und wird separat berichtet.

| Ziel | Quelltrain | Quellval | Zieltrain | Zielval | Zieltest |
|---|---:|---:|---:|---:|---:|
| 1 | 4710 | 543 | 240 | 60 | 1057 |
| 2 | 4417 | 512 | 240 | 60 | 1381 |
| 3 | 4601 | 532 | 240 | 60 | 1177 |
| 4 | 5294 | 609 | 148 | 40 | 519 |
| 5 | 4682 | 540 | 240 | 60 | 1088 |

Klassen, Sample-Eindeutigkeit, Disjunktheit, Quell-/Zielzuordnung, Abdeckung
aller Samples und Replay-Zugehörigkeit sind geprüft. `split_counts.json`
enthält die Klassenanzahlen, `target_XX/splits.json` die festen IDs.

## Zeitkontrollen nach dem regulären Vergleich

Für Zielperson 1, Seeds 10/11/12, CfC Mean Pooling:

- A: echte Zell-Zeitabstände und echte 16 Zeit-Embeddingmerkmale (bereits regulär).
- B (`constant_cell`): konstante Zell-Zeitabstände, ursprüngliches Embedding.
- C (`constant_all`): dieselben konstanten Abstände und daraus neu berechnete
  Sinus-/Kosinusmerkmale in allen 16 Eingabekanälen.

Die Konstante ist der Mittelwert positiver Paketintervalle ausschließlich im
Quelltraining. Erstes Delta und Padding-Delta sind null. Eingabe-Padding bleibt
-1; Signalmerkmale ab Spalte 16 bleiben exakt erhalten. Keine Skalierung durch
Statistiken von Zielperson oder Validierungs-/Testdaten. Varianten B/C werden
vollständig neu trainiert, kein bloßes Umschalten bei der Inferenz.
Sequenzlänge und Signaldynamik bleiben natürlich erhalten; dies entfernt die
explizite Information über variable Paketintervalle, nicht jede zeitliche Struktur.

Zusätzlich sechs CfC-Trainings, insgesamt 36 Bedingungen bzw. 34 neue Läufe.

## Auswertung und Betrieb

`summary.json` wird nach jedem Lauf aktualisiert: Testaccuracy/Macro-F1 und
gewähltes Vortraining, Seed-Mittelwerte und Stichprobenstandardabweichungen
je Zielperson, gleich gewichtete Personenmittel und Streuung zwischen diesen
Personenmitteln. Für Zeitkontrollen werden gepaarte Differenzen zu A je Seed
und deren Mittelwert/Streuung ausgewiesen. Unvollständige Werte sind markiert.

```bash
cat results/nfs_fi/overnight_mean_time/queue_status.json
tail -f results/nfs_fi/overnight_mean_time/queue.log
tail -f results/nfs_fi/overnight_mean_time/logs/t01_s11_gru_native.log
```

Das aktuelle Trainingslog steht auch im Feld `log` der Queue-Statusdatei.
`queue.log` enthält Queue-Fehler, die Epochen stehen in den individuellen Logs.
Eine Datei `STOP_AFTER_CURRENT` im Ergebnisordner verhindert weitere Starts.
Ein exklusives Queue-Lock verhindert Doppelstarts. Fehlgeschlagene Jobs werden
in `failures.json` erfasst; unabhängige Jobs laufen weiter. Unvollständige
Trainings werden nicht überschrieben. Mindestreserve 1 GiB Disk, GPU-Start
erst ab 3 GiB frei, GPU-Allocatorlimit 40 Prozent wie bisher.

`preflight.json` enthält die erfolgreichen Prüfungen zur Zeittransformation
und reproduzierbaren Splits. Jeder neue Lauf prüft erneut die Original-MAT-
Hashes und Zuordnung der nativen Zeitmerkmale. Keine weiteren Downloads.

Grenzen: Domains 1–5 decken nicht alle Umgebungen ab; kein vollständiger
56-Personen-Paperversuch. Bekannte Normalisierung vor dem Split bleibt
erhalten. Zielperson 1 wurde zuvor wiederholt betrachtet. Unterschiedliche
Hyperparametersuchbudgets und zusätzlicher direkter CfC-Zeitzugriff bleiben
transparent; Ergebnisse sind explorativ. Domain 4 hat deutlich kleinere Klassen.
