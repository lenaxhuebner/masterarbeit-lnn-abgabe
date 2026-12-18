# Zeitstempelprüfung der verwendeten WISDOM-Aufnahmen

Geprüft: alle 18 verwendeten Rohdateien, zusammen **812.754 gültige
IQ-Pakete**, sowie alle 7.578 vorbereiteten 100er-Fenster. Keine Intervalle
über Datei- oder Modellfenstergrenzen hinweg berechnet.

## Bedeutung und Beispiel

`local_timestamp` ist laut Datensatzmetadaten die lokale Paketempfangszeit
in Mikrosekunden, keine UTC-Zeit. Die dokumentierte Genauigkeitsbedingung
(Modem-/Light-Sleep ausgeschaltet) wurde nicht am Aufnahmegerät verifiziert.
`rel_timestamp` ist dagegen die Systemzeit beim Drucken der Logzeile.

Erste drei gültige Pakete aus `lab_walking_1685507226.876064.txt`:

```text
local_timestamp [µs]: 1250115884, 1250116257, 1250138595
Δt [ms]:                        0,373,      22,338
```

## Paketabstände innerhalb der Rohaufnahmen

| Kennzahl | Δt |
|---|---:|
| Minimum | 0,156 ms |
| Median | 2,396 ms |
| Mittelwert | 6,834 ms |
| 95. Perzentil | 18,917 ms |
| 99. Perzentil | 25,227 ms |
| Maximum | 355,294 ms |
| Variationskoeffizient | 1,386 |

812.736 Intervalle: davon 5.825 über 50 ms (0,717 %), 1.237 über 100 ms
(0,152 %), keines über 1 s. Kein fehlender, doppelter oder rückwärtslaufender
Zeitwert; keine Überlauf-/Resetkorrektur erforderlich. Die Abstände sind
deutlich unregelmäßig. Die Schwellen sind deskriptive Größen, keine Definition
von Paketverlust.

## Tatsächlich verwendete 100er-Fenster

Alle Fensterzeitvektoren stimmen exakt mit den zugehörigen Rohpaketen überein.
Innerhalb der Fenster: Median 2,393 ms, Mittel 6,832 ms, Maximum 355,294 ms.

- 4.616 Fenster (60,91 %) enthalten eine Lücke über 50 ms.
- 968 Fenster (12,77 %) enthalten eine Lücke über 100 ms.
- Zeit vom ersten bis zum letzten Paket: Median 0,6683 s,
  95. Perzentil 0,7890 s; Spannweite 0,5825–1,7996 s.

Ein 100er-Fenster umfasst 99 innere Intervalle und hat keine feste Dauer.

## Paketverluste sind nicht eindeutig quantifizierbar

Es fehlen fortlaufende Sender-Sequenznummern, ein Sendepaketzähler und ein
verifiziertes starres Sendezeitraster. Lücken können durch wechselnde
Sendeabstände, WLAN-Zugriff/Verzögerungen oder fehlende Empfangs-/Logpakete
entstehen. Aus Δt allein lassen sich diese Ursachen nicht unterscheiden.
Die 0,152 % Intervalle über 100 ms sind insbesondere **keine Verlustquote**.

27 geloggte gültige IQ-Pakete haben `rx_state != 0`, laut Metadaten ein
Fehlerstatus. Diese Pakete sind im Log vorhanden, zählen also keine fehlenden
Sendepakete. Umgekehrt beweist `rx_state=0` bei den übrigen Paketen keine
verlustfreie Übertragung.

Der Originalparser überspringt insgesamt 14 unvollständige/nicht passende
Fragmente. Keine ansonsten geparste Zeile wurde wegen ungültiger IQ-Werte
ausgeschlossen. Übersprungene Fragmente und das absichtliche Abschneiden der
ersten/letzten 1.500 gültigen Pakete je Datei sind von Funkverlust zu trennen.

Die bisherigen LSTMs verwenden keine Paketzeiten als Modellinput. Für einen
CfC/LTC-Vergleich sind sie in den Provenienzdateien passend zu den CSI-Werten
erhalten. Ein Vorteil zeitbewusster Modelle ist damit noch nicht nachgewiesen.

[Alle Kennzahlen](audit.json), [je Rohaufnahme](per_recording.csv).
Reproduzieren: `.venv/bin/python scripts/audit_wisdom_timestamps.py`.
