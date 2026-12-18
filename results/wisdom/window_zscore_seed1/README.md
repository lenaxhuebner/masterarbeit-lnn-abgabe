# WISDOM: Amplitudenstandardisierung und gepaarter Zeitvergleich

Dieser Pilot reduziert aufnahmebezogene Amplitudensignaturen mit derselben
Standardisierung wie im NFS-Fi-Versuch. Verglichen werden LSTM und CfC mit
echten beziehungsweise konstanten Zeitabständen, jeweils mit Seed 1.

## Transformation

Für jedes einzelne 50-Paket-Fenster und jeden der 50 Kanäle:

`z[t,c] = (a[t,c] - mean_t(a[:,c])) / std_t(a[:,c], ddof=0)`

Standardabweichungen ≤1e-8 ergeben einen Nullkanal. Die Berechnung erfolgt in
float64, gespeichert wird float32. Keine Statistik wird aus anderen Fenstern,
Klassen oder Splits gelernt. Das entspricht der Operation
`amplitude_sequence_zscore` aus `scripts/run_nfsfi_validation_comparison.py`.

Das entfernt kanalweise Offset und Skalierung des Fensters. Relative Verläufe,
Korrelationen, zeitliche Reihenfolge und andere höhere Merkmale bleiben
vorhanden. Insbesondere macht Standardisierung Zeitstempel nicht automatisch
informativer. Globale Standardisierung allein hätte die aufnahmespezifischen
Mittelwertunterschiede nicht entfernt.

Original-Clipping bleibt als vorheriger Schritt erhalten. Dessen Perzentil
wurde im alten Originalprotokoll vor dem Split mit dem gesamten Datenbestand
ermittelt; dieser historische Einfluss wird hier nicht nachträglich entfernt.
Die Standardisierung benötigt das vollständige Fenster und ist deshalb ein
Offline-Verfahren, kein kausaler Online-Filter. Bei späteren Paketverlusttests
muss ausdrücklich festgelegt werden, ob vor oder nach Paketentfernung
standardisiert wird; hier gibt es keine künstlichen Paketverluste.

## Daten und Prüfungen

- Separater Cache: `data/processed/wisdom/window_zscore_50x50/`.
- Originalcache bleibt erhalten. 12.285 Train-, 1.365 Validierungs- und 1.517
  Testfenster, jeweils 50×50, unveränderte Reihenfolge.
- Labels und Zeit-/Fensterprovenienz wurden byteidentisch kopiert; native
  Zeitstempel und Paketabstände unverändert.
- Alle Splits wurden unabhängig je eigenem Fenster transformiert. Keine neue
  Testauswertung; das Transformieren des Testcaches lernt keine gemeinsamen Statistiken.
- Abweichungen der Mittelwerte von0 und variablen Standardabweichungen von1
  sind kleiner als5e-8. Konstante Kanäle:5 im Training,0 in der Validierung,
  3 im Test, jeweils gezählt als Fenster-Kanal-Paare.
- Positive kanalweise affine Transformationen vor dem Z-Score wurden auf
  32 Trainingsfenstern als Invarianzkontrolle geprüft.
- Vorwärtsrechnung und endliche Gradienten für alle drei Varianten auf vier
  Trainingsfenstern CPU-geprüft. Kein Modellfit in dieser Vorprüfung.
- CfC-Adapter zusätzlich gegen die vorhandene PyTorch-Referenz einschließlich
  Zeitgradienten geprüft. Anfangsgewichte werden explizit aus den gespeicherten
  Ausgangsgewichten des jeweiligen bisherigen Seed1-Modells geladen.

Details: [preparation_checks.json](preparation_checks.json),
[cpu_preflight.json](cpu_preflight.json),
[Protokoll](protocol.json).

## Trainingsvergleich

1. LSTM70→35, Mittelwert aller zweiten Schichtzustände, keine direkte Zeiteingabe.
2. CfC70→35, gleiche Auslese, echte Paketabstände in Sekunden.
3. Derselbe CfC mit identischen Anfangsgewichten, konstante Abstände aus dem
   mittleren Trainingsabstand; erster Abstand weiterhin0.

Seed1, Adam0,0003, Batch8, maximal100 Epochen und bisherige EarlyStopping-Regeln
auf Validierungsverlust. Keine weiteren Hyperparameteränderungen. LSTM und CfC
haben weiterhin unterschiedliche Parameterzahlen (49.136 bzw.42.244).
Die real/konstant-CfC-Varianten sind dagegen architekturgleich.

Alle neuen Vorhersagen ausschließlich auf den bisherigen1.365
Validierungsfenstern. Modellwahl über Validierungsverlust, keine Testmetrik.
Der alte Fenstersplit enthält nach wie vor Aufnahmen in mehreren Teilmengen.
Damit ist dies ein explorativer Ein-Seed-Pilot ohne Aussage zur Generalisierung
auf unbekannte Personen oder Orte. Vorhandene passende Original-Amplituden-
Validierungswerte werden getrennt als Referenz dargestellt.

Alle drei Bedingungen sind abgeschlossen; siehe [Laufstatus](status.json)
und [Ergebnisvergleich](RESULTS.md). Die Startkommandos und Prozessmetadaten
sind in [process.json](process.json) dokumentiert.

## PDF-Abbildungen

- [Amplituden vorher/nachher](../../../figures/wisdom/window_zscore/wisdom_amplitude_before_after_zscore.pdf):
  dieselben Validierungsfenster aller sechs Klassen, Auswahl nahe der medianen
  Klassendauer; drei über Trainingsvarianz gewählte Kanäle. Identische Zeiten.
- [Standardisierungskontrolle](../../../figures/wisdom/window_zscore/wisdom_standardization_check.pdf):
  mittlere Kanalmittelwerte und Kanalstreuungen pro Validierungsfenster vor/nach
  Transformation. Keine Klassifikatoren in dieser Darstellung.

PDF-Ausgabe,15cm breit, Computer Modern Roman12 TeX-pt. Keine PNGs.
Beispiel-IDs und Kanalwahl: [plot_provenance.json](plot_provenance.json).

Reproduktion:

```bash
.venv/bin/python scripts/prepare_wisdom_standardized.py
results/deepseg/setup/venv/bin/python scripts/run_wisdom_standardized.py
```

Die Queue verwendet eine Sperrdatei gegen parallele Doppelstarts.
`STOP_AFTER_CURRENT` im Ergebnisordner stoppt sie zwischen Läufen bzw. während
des Wartens auf die GPU. Abgeschlossene Läufe werden nicht überschrieben.
