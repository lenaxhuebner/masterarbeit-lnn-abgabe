# Diagnose des schwächeren CfC-Laufs

Gespeicherte Bestzustände untersucht; keine neuen Trainingsläufe, keine
Parameterwahl anhand neuer Testauswertungen. Die folgenden zusätzlichen
Messungen verwenden ausschließlich Trainings- und Validierungsfenster.

## 1. Bereits der Trainingsbestand wird schlechter erkannt

Beide Modelle im Inferenzmodus mit ihren gespeicherten BatchNorm-Statistiken:

| Bestand | LSTM | CfC |
|---|---:|---:|
| Trainings-Accuracy | 98,45 % | 74,42 % |
| Validierungs-Accuracy | 95,45 % | 74,78 % |

Beim CfC liegen Training und Validierung nahe beieinander. Damit erklärt
ein bloßer Verlust der Generalisierung die schwache Leistung nicht.
Der Befund passt zu Unteranpassung oder einem Optimierungsproblem dieser
Konfiguration; deren konkrete Ursache ist noch nicht isoliert.
Die Werte sind vollständige Inferenzauswertungen des Bestzustands, keine
über während der Epoche wechselnde Gewichte gemittelten Trainingsmetriken.

## 2. Lokale Eingabesensitivität konzentriert sich auf das Fensterende

Für die ersten 64 Validierungsfenster wurde der Gradient der Crossentropy
nach jedem Eingangsamplitudenwert berechnet, im Inferenzmodus. Pro Paket
wurde die L2-Norm über die 48 Merkmale gebildet; je Fenster wurde durch die
Summe über alle 100 Pakete normiert und danach über die 64 Fenster gemittelt.

| Anteil der normierten Gradientenmasse | LSTM | CfC |
|---|---:|---:|
| Letztes Paket | 6,39 % | 43,47 % |
| Letzte 5 Pakete | 17,60 % | 89,59 % |
| Letzte 10 Pakete | 26,33 % | 97,39 % |
| Letzte 25 Pakete | 46,07 % | 99,98 % |

Das weist bei diesem CfC-Bestzustand auf eine starke lokale Abhängigkeit vom
Fensterende hin. Frühere Eingaben beeinflussen seine aktuelle Entscheidung
in dieser Stichprobe deutlich weniger. Das ist weder eine Attention-
Gewichtung noch ein allgemeiner Beweis der Gedächtniskapazität von CfC.

## 3. Die gelernten Entscheidungen hängen kaum von der Δt-Variation ab

Beim unveränderten CfC-Bestzustand wurden ausschließlich für eine zusätzliche
Validierungsinferenz alle inneren Δt durch den Trainingsmittelwert von
0,006825763 s ersetzt. Der erste Abstand bleibt null.

- Originale Δt: 74,7801 % Validierungs-Accuracy.
- Konstante Δt: 74,6334 %.
- Geänderte Klassenentscheidung: 4 von 682 Fenstern.
- Mittlere absolute Änderung der Klassenwahrscheinlichkeiten: 0,0003084.

Dieser Bestzustand reagiert damit wenig auf die tatsächlich variierenden
Paketabstände. Das beweist weder fehlenden Nutzen der Zeitinformation im
Datensatz noch eine falsche Zeiteinheit: Für einen solchen Schluss sind
getrennte Trainingsablationen nötig. Sekunden sind korrekt aus den
Mikrosekunden rekonstruiert; die Eingangsverdrahtung wurde geprüft.

## Einordnung

Der Lauf ist ein direkter Schichtaustausch mit übernommenen LSTM-
Trainingsparametern und noch nicht auf WISDOM abgestimmten CfC-Einstellungen.
Er erreichte sein bestes Val-Loss-Ergebnis in Epoche7 und stoppte nach17
Epochen; der Verlauf schwankt stark. Das LSTM trainierte79 Epochen.

Der CfC-Adapter stimmt für vorgegebene Gewichte mit den tatsächlichen
PyTorch-Zellen in Ausgaben und Eingabe-/Zustands-/Zeitgradienten bis unter
6e-7 überein; Modell-Reload und Zeitübergabe sind ebenfalls geprüft. Ein
offensichtlicher Fehler in dieser Übertragung erklärt den Abstand somit
nicht. Andere Optimierungs- und Modellierungsursachen sind damit nicht
ausgeschlossen.

Auch im bisherigen Testergebnis ist besonders Gehen betroffen: F1 beim CfC
45,92 %, beim LSTM93,65 %. Das ist mit dem Sensitivitätsbefund vereinbar,
beweist aber noch keinen kausalen Zusammenhang.

Belegt ist: Der konkrete CfC-Bestzustand passt bereits den Trainingsbestand
schlecht an und seine lokale Sensitivität reicht kaum weit in das Fenster
zurück. Ob Lernrate, Initialisierung, Backbone, Zustandsdynamik oder deren
Kombination dafür entscheidend sind, ist ohne kontrollierte neue Versuche
nicht eindeutig bestimmbar.

[Maschinenlesbare Diagnose](diagnostics.json).
Reproduzieren mit der vorhandenen TF-Umgebung:
`scripts/diagnose_wisdom_cfc.py` (GPU-Bibliothekspfade wie beim Training).
