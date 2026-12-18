# Direkter Vergleich mit SiMWiSense

Verglichen am 19.10.2026. Eigener Lauf:
`runs/Classroom_m1_242_seed42/results.json`, genau ein Seed.
Autoren-PDF im offiziellen Repository, Commit
`b15c2548c22c7bbdf8fc78c60397c4d75aa9a237`, AbschnittIV.B,
gedruckte Seiten51–52 (=PDF-Seiten6–7).

## Vergleichbare Aufgabe und Resultate

Eigener Versuch: Baseline-CNN, Classroom→Classroom, EmpfängerM1→M1,
20 Aktivitätsklassen, 50 CSI-Pakete, 242 Unterträger, Real/Imaginär.
Test-Accuracy **97,7577%**, Macro-F1 **97,2493%**, Weighted-F1 **97,7500%**.
19.712 ausgewertete Testfenster; EarlyStopping nach12 Epochen,
gewählter Checkpoint aus Epoche8 (Minimum Val-Loss).

| Referenz im Paper | Wert | Verhältnis zu unserem Versuch |
|---|---|---|
| Fig.12: Classroom, M1, Baseline-CNN | ca.97,7% grafisch abgelesen | Nächstpassende Baseline; numerisch sehr nahe an97,76% |
| Fig.13: Classroom, M1, 242 Unterträger | ungefähr97%, grafisch | Ebenfalls passende Parameter, Balkenhöhe weicht etwas von Fig.12 ab |
| Fig.14a: Classroom, M2, 242 Unterträger | exakt98,66% angegeben | Anderer Empfänger/Zielperson; kein direkter M1-Referenzwert |
| AbschnittIV.B: Classroom-Mittel über die Empfänger | 97,37% im Text | Mittelwert, unser Lauf umfasst nurM1 |

Die grafischen Werte sind keine mit zwei Nachkommastellen publizierten
Messzahlen. Insbesondere **nicht**98,66% als M1-Ziel ausgeben. Fig.14 nennt
M2 ausdrücklich in der Bildunterschrift.

## Interne Unstimmigkeiten der Paperdarstellung

Fig.12 und Fig.13 liefern für Classroom/M1 bei voller Unterträgerzahl nicht
genau dieselbe Balkenhöhe. Auch Fig.12-Legende und Textmittelwerte scheinen
nicht zusammenzupassen: Die dort als Classroom markierten Balken liegen grob
zwischen97,7 und99,2%, während der Text den Classroom-Mittelwert97,37% nennt.
Office/Classroom könnten in Text oder Legende vertauscht sein. Das ist eine
Beobachtung der Darstellung, **keine geklärte Korrektur des Papers**; Namen
werden nicht eigenmächtig umetikettiert. Alle Angaben deshalb mit konkretem
Fundort und jeweiligem Umfang berichten.

Für Macro-F1 oder Weighted-F1 ist in diesen Baseline-Abbildungen kein
entsprechender Referenzwert angegeben. Unsere F1-Werte lassen sich damit
nicht direkt gegen eine gleich definierte Paperzahl vergleichen.

## Was damit bestätigt ist

Das veröffentlichte Baseline-Modell erzielt mit unserem nachvollziehbaren
Classroom/M1-Datenpfad dieselbe hohe Leistungsgrößenordnung wie im Paper.
Die direkt passende Fig.12-Baseline ist numerisch nahezu getroffen. Das
ist ein brauchbarer Ausgangspunkt für den späteren eigenen LSTM/CfC-Vergleich.

Keine nachgewiesene numerisch exakte oder statistisch äquivalente Reproduktion:

- Autorensplit Train/Val nicht fixiert/veröffentlicht; hier Seed42 und feste
  Dateireihenfolge. Der zeitlich getrennte Testabschnitt folgt Originalcode.
- Proportionale MATLAB-Paketgrenzen werden in Python explizit gerundet;
  originale MATLAB-Ausführung wurde nicht gegen alle Grenzen geprüft.
- Ein Lauf für einen Empfänger und Raum, keine vollständige Nachbildung der
  Mittelwerte über drei Empfänger und drei Räume und keine Mehrseed-Studie.
- Testzahlen wie beim Originalgenerator nur über volle64er-Batches,
  37 zusätzliche Testfenster nicht ausgewertet.
- Das ist die überwachte CNN-Aktivitätsklassifikation, kein FREL-Few-shot-
  Adaptationsergebnis und keine Gesamtbewertung der Personenzuordnungsstufe.

## Quellen

- [Autoren-PDF, Seite52/Fig.12–14](https://kfoysalhaque.github.io/assets/pdf/simwisense.pdf#page=7)
- [Gepinnte Paperfassung im Originalrepository](https://github.com/kfoysalhaque/SiMWiSense/blob/b15c2548c22c7bbdf8fc78c60397c4d75aa9a237/SiMWiSense.pdf)
- [Eigene Resultate](runs/Classroom_m1_242_seed42/results.json)
- [Vollständiges Versuchsprotokoll](README.md)
