# Zusätzlicher Paketverlust: kurzer Inferenz-Pilot

Keine neuen Trainings. Bereits ausgewählte FT-Checkpoints für Personen1–3,
Trainingsseed10, Mean Pooling, alle16 Zeit-Embeddingmerkmale null.

Vier Auswertungen je Bedingung:

- GRU ohne Embedding.
- CfC ohne Embedding mit echten aufsummierten Zeitabständen verbleibender Pakete.
- Derselbe CfC mit konstanten Zell-Zeitabständen (Gewichte unverändert).
- Ohne Embedding und mit konstanten Abständen trainierter CfC, konstant ausgewertet.

Die zweite und dritte Variante haben identische Gewichte und Eingabesignale;
nur die explizite Zeitinformation der Zelle wird umgeschaltet. Letzteres ist
eine Inferenzkontrolle, kein erneutes Training und kein unabhängig optimiertes
Modell. Die vierte Variante kontrolliert den Training-/Inferenz-Unterschied.

Zusätzliche Ausfallraten0/20/50/70/90Prozent. Zwei Muster: gleichmäßig zufällig
gewählte Paketindizes (exakte Anzahl statt Bernoulli-Ausfällen) und ein
zusammenhängender Ausfallblock. Drei Maskenseeds101/102/103 sind Wiederholungen
der Störung, keine zusätzlichen Trainingsseeds. Dieselben behaltenen Indizes
für alle Modelle/Zeitvarianten. Masken sind pro Sample reproduzierbar und
über die Raten geschachtelt. Erstes und letztes Paket bleiben immer erhalten;
die tatsächliche Ausfallrate ist bei sehr kurzen Sequenzen daher kleiner.

Pakete werden entfernt, nicht interpoliert oder durch Nullen ersetzt. Die
echten Restabstände werden aus der kumulativen Originalzeit berechnet; die
ursprüngliche Beobachtungsdauer bleibt erhalten. Eingabe-Padding ist -1,
Delta-Padding0. Es wird nur über die gültigen verbleibenden Hidden States
gemittelt. Durch das garantierte erste/letzte Paket entspricht der Versuch
nicht uneingeschränktem natürlichem Paketverlust.

Vor den Störungen müssen die Nullverlust-Vorhersagen der drei trainierten
Modelle exakt ihren gespeicherten bisherigen Testvorhersagen entsprechen.
Die konstante Inferenzkontrolle am nativ trainierten CfC erhält einen eigenen
Nullverlust-Basiswert. Die Konstante stammt aus dem jeweiligen Quelltraining.

25 Maskenbedingungen pro Zielperson, vier Varianten, drei Personen =300
Metrikzeilen. Ausführung ist auf29Minuten begrenzt und prüft das Budget zwischen
Inferenzbatches; vollständig gepaarte Bedingungen werden laufend gespeichert.
Keine laufenden langen Trainings, keine neue Datenübertragung.

`preflight.json`: deterministische/geschachtelte Masken, Erhalt von Endpunkten
und Beobachtungsdauer, Behandlung sehr kurzer Sequenzen. Originaldaten und
native Zeitzuordnung werden wie bisher geprüft. Checkpointpfade/Hashes werden
je Zielperson protokolliert.

```bash
tail -f results/nfs_fi/packet_loss_pilot_seed10/evaluation.log
cat results/nfs_fi/packet_loss_pilot_seed10/status.json
```

`summary.json` enthält Einzelmetriken, Konfusionsmatrizen und mittlere absolute
Accuracy/Macro-F1 sowie Abfall gegenüber der jeweiligen Nullverlust-Basis.
Die drei Personen werden nach Mittelung der Masken gleich gewichtet.
Pro Bedingung gibt es eine komprimierte NPZ mit Labeln, Vorhersagen,
Sample-IDs und behaltenen Indizes. `STOP_AFTER_CURRENT` beendet die Folge vor
der nächsten vollständigen Bedingung. Bestehende Resultate bleiben erhalten.

Grenzen: explorative bekannte Tests, ein Trainingsseed, drei Zielpersonen,
offizielle Normalisierung vor dem Split. Keine Aussage über die natürliche
Paketverlustrate und keine Untersuchung von Training mit Ausfallaugmentation.
