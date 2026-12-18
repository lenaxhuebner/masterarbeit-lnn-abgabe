# WISDOM: direkte Paketzeitprobe vom 21. Oktober 2026

**Nachtrag:** Die anschließende [Paper-/Code-/Datenzuordnung](../assignment_20261021/README.md)
bestätigt 50 × 50 auch in fünf gespeicherten Keras-Modellen und legt
`har_rnn_34` als konkrete Code-/Artefaktreferenz fest. Die Abweichung zu
beiden Papers (100 × 48) bleibt bestehen; Personen-/Wiederholungslabels
sind öffentlich weiterhin nicht zugeordnet.

WISDOM wird aufgrund der Nutzerpräferenz für echte Paketzeitstempel priorisiert.
Keine neuen Trainingsläufe oder vollständigen Datensatzdownloads gestartet.

## Quellen und Umfang

- Autorenprojekt: https://sense.cse.iitm.ac.in/wisdom/
- Originalcode: https://github.com/senselab-iitm/wisdom
- Bereits lokal geprüfter Code-Commit: `577ca900e4048d7a0b914d763049841d546d9484`.
  Kein neuer Abgleich sämtlicher Remote-Dateien in dieser Prüfung.
- Öffentlicher Lab-Ordner erneut erreichbar:
  https://drive.google.com/drive/folders/1pG9KwWSVSi4LEPWf-7x9Nx0HV4g3ne2r
- Je höchstens 2.000.000 Byte vom Anfang zweier Rohdateien geladen.
  Dateien sind ausdrücklich Präfixe, keine vollständigen Aufnahmen.
  Download-URLs, Dateihashes und HTTP-Metadaten stehen in `*_download.json`.
- `walking_prefix.txt`: `lab_walking_1685507226.876064.txt`.
- `jumping_prefix.txt`: `lab_jumping_1685508067.7758608.txt`.

Die ersten Zeilen sind bereits unvollständige Datensätze im empfangenen
Downloadpräfix; auch das künstliche Ende kann eine Zeile abschneiden.
Pro Präfix werden zwei unvollständige Zeilen ausgeschlossen. Keine
Zusammenfügung getrennter Aufnahmen. Alle akzeptierten Zeilen haben
25 Nutzfelder, 128 ganzzahlige IQ-Komponenten und `rx_state=0`.

## Gemessene Zeitabstände

`local_timestamp` wird gemäß offizieller `esp_col_desp.md` als lokale
Paketempfangszeit in Mikrosekunden interpretiert. `rel_timestamp` bezeichnet
dagegen die Systemzeit beim Drucken. Die dokumentierte Genauigkeitsbedingung
(Modem-/Light-Sleep ausgeschaltet) wurde am Aufnahmegerät nicht überprüft.

| Lab-Präfix | Pakete | Dauer | Median Δt | Mittel Δt | p99 Δt | Max Δt | CV | Δt > 100 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gehen | 4.760 | 33,262 s | 2,281 ms | 6,989 ms | 34,462 ms | 140,822 ms | 1,469 | 12 |
| Springen | 4.707 | 32,452 s | 2,274 ms | 6,896 ms | 28,031 ms | 225,087 ms | 1,513 | 11 |

Keine doppelten oder rückwärtslaufenden Zeitwerte in diesen Präfixen;
keine Überlaufkorrektur angewendet. Beide Ausschnitte sind unregelmäßig.
Das ist kein Vollaudit aller Personen, Klassen und Orte und kein Beleg
eines CfC-/LTC-Leistungsvorteils. Paketverlust lässt sich aus Δt allein
nicht von anderen Ursachen variierender Empfangsabstände unterscheiden.

Die Nutzfelder `csi_len` nennen teils 256 und teils 384, während die geloggten
IQ-Listen 128 Integer enthalten. Der Originalparser akzeptiert solche Listen.
Die Bedeutung dieser Längenabweichung und die physische IQ-Reihenfolge sind
vor einem korrigierten Decoder gesondert zu klären; hier wurden keine
CSI-Werte umgedeutet.

## Konsequenzen für den Modellvergleich

1. Der Originalparser liest die Zeiten, die Segmentierungsfunktion gibt sie
   jedoch nicht weiter. Für CfC/LTC müssen IQ-Werte und Zeitvektor mit exakt
   derselben Gültigkeitsmaske und denselben Paketindizes verarbeitet werden.
2. Workshop-Paper: 100 Pakete × 48 Unterträger und ungefähr 90–100 Pakete/s.
   Vorhandener öffentlicher Code: 50 × 50, drei Orte in der Trainingsdateiliste.
   Die beiden Präfixe liegen im Mittel bei ungefähr 143–145 Paketen/s.
   Paper- und Codeprotokoll daher getrennt dokumentieren; keine Zusage der
   Reproduktion der berichteten ungefähr 95 % Accuracy mit Code-Defaults.
3. Der Code entfernt `1500` Pakete an jedem Rand und nennt dies zehn Sekunden.
   Das ist keine garantierte Zeitdauer. Für eine Code-Reproduktion beibehalten,
   für einen eigenen zeitbasierten Versuch tatsächliche Zeiten verwenden.
4. Originalaufteilung: zufällig 81/9/10 auf nichtüberlappenden Fenstern.
   Fenster derselben Aufnahme können in mehreren Teilmengen liegen. Zusätzlich
   wird das 99.-Perzentil zum Clipping vor der Aufteilung aus allen Daten
   berechnet. Für eine eigene Generalisierungsstudie aufnahmeweise aufteilen
   und Vorverarbeitungsparameter ausschließlich am Training bestimmen.
5. Personen-/Wiederholungszuordnung in den öffentlich beschriebenen Dateinamen
   nicht belegt. Die Paperangabe fünf Personen reicht nicht als Nachweis,
   dass ein striktes LOSO mit dem veröffentlichten Material durchführbar ist.

Empfehlung: WISDOM weiterverfolgen. Zunächst Datenbestand, Personenmetadaten
und passende Paper-/Codeversion klären; danach dokumentierte LSTM-Referenz
und eigener LSTM/CfC/LTC-Vergleich mit erhaltenen Paketzeiten.

Reproduzierbare Auswertung (ab Projektwurzel):

```bash
.venv/bin/python results/dataset_search/after_wimans/round3/WISDOM/time_probe_20261021/analyze.py
```

Ergebnis: `time_probe.json`. Einheiten und Umfang sind dort ebenfalls angegeben.
