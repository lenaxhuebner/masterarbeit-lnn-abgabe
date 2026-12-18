# WiMANS: zusätzliche Paketverluste bei bestehenden nativen Modellen

Explorativer Robustheitstest mit künstlichem Paketverlust. Keine neuen
Trainingsläufe und keine Änderung der Modellauswahl. Ein bestehendes natives
LSTM und der unvollständig trainierte native CfC, jeweils Trainingsseed39,
werden auf denselben377 bisherigen Testaufnahmen ausgewertet.
Die früheren Multi-Seed-Mittelwerte sind nicht die Seed39-Kontrollwerte.

## Daten und Masken

Die gelöschten Amplitudenexports der377 Testaufnahmen werden gezielt erneut
geladen (1.188.853.936 Bytes unkomprimiert, ca.1,11GiB). Kein Trainingsbestand
und keine vollständigen Roh-MATs werden heruntergeladen. SHA256 muss mit dem
ursprünglichen Downloadmanifest und dem damaligen vollständigen Raw→Amplitude-
Vergleich übereinstimmen. Die bereits vorhandenen Originalzeitstempel werden
beibehalten und auf Paketzuordnung geprüft.

Je Modell19 Bedingungen: ohne zusätzliche Verluste und10/30/50 % zusätzliche
Verluste, zufällige Einzelpositionen oder ein zusammenhängender Block, jeweils
Maskenseeds101–103. Pro Aufnahme werden exakt floor(rate*N) Pakete entfernt.
Erstes und letztes Paket bleiben erhalten. Die restlichen Pakete behalten
ihre Reihenfolge, Werte und tatsächlichen Zeitstempel. Kein Interpolieren
oder Ersetzen entfernter Pakete durch Nullen. Batchpadding wird wie im
vorhandenen Modell maskiert. Masken sind reproduzierbar und für beide
Modelle identisch gespeichert.

CfC bekommt aus den verbleibenden Zeitstempeln neu berechnete Zeitdifferenzen.
Die bestehende Modellimplementierung skaliert diese intern von Sekunden auf
Millisekunden, genau wie beim Training. LSTM ignoriert explizite Zeiten.
Der erste Abstand ist0; die Summe der Abstände muss der unveränderten
Aufnahmedauer entsprechen. Die tatsächliche ursprüngliche Funkverlustquote
ist unbekannt; Prozentangaben bezeichnen ausschließlich zusätzliches Entfernen.

## Auswertung

Die verlustfreie Bedingung wird gegen die gespeicherten Seed39-Vorhersagen
geprüft, bevor der jeweilige Modellvergleich freigegeben wird.
Originale Sigmoid-Schwelle0,5 und Mehrfachaktivitätsentscheidungen bleiben
erhalten; kein erzwungenes Argmax. Berichtet werden:

- personenweise Exact-Match-Accuracy einschließlich Abwesenheit;
- Exact-Match-Aktivitätsgenauigkeit bei tatsächlich anwesenden Personen;
- multilabel Macro-F1 bei anwesenden Personen;
- Abwesenheitsgenauigkeit, Presence-Recall und Mehrfachvorhersagen;
- Änderung gegenüber der verlustfreien Kontrolle.

Mittelwerte/Standardabweichungen beziehen sich ausschließlich auf drei
Verlustmasken, nicht auf mehrere Trainingsseeds. Dieselben377 Aufnahmen
werden mehrfach ausgewertet; dies sind keine neuen unabhängigen Beispiele.
Wegen vieler Abwesenheitsziele darf stabile Gesamt-Accuracy nicht allein als
stabile Aktivitätserkennung interpretiert werden. Schwache Aktivitätsbaseline,
unvollständiger CfC-Lauf und frühere Checkpointwahl nach Testaccuracy begrenzen
die Aussagekraft. Kein allgemeiner Nachweis einer Überlegenheit von LSTM/CfC.

## Ablauf und Dateien

Queue: `scripts/queue_wimans_packet_loss.py`.
Auswertung: `scripts/evaluate_wimans_packet_loss.py`.
Download in Projekt-venv; GPU-Auswertung in vorhandener WiMANS-Pythonumgebung.
Die CfC-Zelle wird wie bei der vorherigen Auswertung kompiliert; der Cache
liegt lokal unter `data/processed/wimans/packet_loss_inductor`.

```bash
cat results/wimans/packet_loss/queue_status.json
cat results/wimans/packet_loss/status.json
tail -f results/wimans/packet_loss/evaluating.log
```

Nach Abschluss: `summary.csv`, `summary.json`, `partial_results.json`,
gespeicherte Vorhersagen und Masken. `protocol.json` dokumentiert Zeitdatei-
Hashes, Test-IDs und Bedingungen. Ohne zusätzliche Abbildungen; falls später
gewünscht, für WiMANS ausschließlich PDFs und keine present-only-Matrizen.

Geprüft vor Start: Syntax, deterministische Masken, exakte Verlustanzahl,
zusammenhängende Blockmaske, erhaltene Randpakete und akkumulierte Zeitlücken.
Die vollständige Quellen-/Baselineprüfung erfolgt im Lauf und stoppt bei Fehlern.

## Ergänzte F1-Auswertung

Zusätzlich zum bisherigen F1 nur bei Anwesenden wurden Macro-, Micro- und gewichteter Aktivitäts-F1 über alle Personenpositionen aus den gespeicherten Vorhersagen berechnet: [F1-Übersicht](../f1_scores/summary.csv), [Einzelwerte](../f1_scores/per_run.csv), [Definitionen](../f1_scores/README.md). Falsch vorhergesagte Aktivitäten bei Abwesenheit zählen als False Positives. Paketverlustwerte beziehen sich weiterhin nur auf Trainingsseed39, die Streuung auf Verlustmasken.
