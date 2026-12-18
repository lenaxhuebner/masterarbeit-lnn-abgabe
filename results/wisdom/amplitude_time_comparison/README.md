# WISDOM und GJWiFi: Amplituden und Nutzen der Zeitinformation

Explorative Diagnose vom 22. Oktober 2026. Keine neuen neuronalen Trainingsläufe.
Neue Diagnosen verwenden ausschließlich vorhandene Trainings-/Validierungsdaten.
Die Abbildung zur CfC-Zeitkontrolle verwendet zusätzlich bereits gespeicherte
GJWiFi-Testresultate; diese wurden weder neu ausgewertet noch zur Modellauswahl verwendet.

## Wichtigste Ergebnisse

1. WISDOM ist im bisherigen Fenstersplit weitgehend über zeitlich gemittelte
   Amplituden erkennbar: eine feste ExtraTrees-Probe mit nur 50 Kanalmittelwerten
   erreicht 90,37 % Macro-F1 auf der Validierung. Diese Eingabe enthält weder
   Paketfolge noch Zeitstempel. Nur die Kanalstreuungen erreichen 54,08 %.
2. Die gleiche Mittelwert-/Streuungsprobe fällt beim Auslassen eines kompletten
   WISDOM-Orts auf 9,28 % (Lab), 35,21 % (Parking) bzw. 18,72 % (Corridor)
   Macro-F1. Der ungewichtete Ortsmittelwert beträgt 21,07 %. Das spricht für
   eine starke Abhängigkeit der einfachen Amplitudenmerkmale von Aufnahme/Ort.
   Es beweist keinen bestimmten physikalischen Störfaktor und ist kein CfC-LOSO-Test.
3. Die WISDOM-Fenster umfassen im Median nur 0,318 s (50 Pakete), GJWiFi etwa
   0,997 s. Das begrenzt die Interpretation von Unterschieden der Dynamik.
4. WISDOM besitzt deutlich unregelmäßige Paketabstände. Größere Abstände sind
   aber nur schwach mit größeren Amplitudenschritten verbunden (gepooltes
   Spearman-ρ = 0,087). Bei GJWiFi ist dieser Zusammenhang ebenfalls schwach.
   Dies ist eine deskriptive Analyse; sie schließt komplexe zeitliche Merkmale
   nicht aus. Keine Signifikanztests auf voneinander abhängigen Paketen.
5. Auch GJWiFi ist bisher kein belastbarer positiver Kontrollfall für den
   Nutzen genauer Zeiten: Bei denselben CfC-Gewichten verändert das Schließen
   künstlicher Verlustlücken den gemittelten Macro-F1 um maximal 0,031
   Prozentpunkte (beide Verlustarten, 0–50 %). CfC gegen LSTM vergleicht
   verschiedene Modelle und isoliert die Zeitinformation nicht.

## Grafiken

Alle Abbildungen liegen ausschließlich als PDF unter
`figures/wisdom/amplitude_time_comparison/`:

- `walking_time_axes`: gleiche Amplitudenwerte mit nativen bzw. gleichmäßig
  verteilten Zeitpositionen. Pro Datensatz ein Gehfenster nahe der medianen
  Dauer und Varianz; keine Auswahl anhand von Modellergebnissen. Drei Kanäle
  mit höchster zeitlicher Varianz in den Trainingsfenstern. Pro Fenster für
  die Darstellung zentriert; dadurch lassen sich hier keine Klassenoffsets ablesen.
- `class_amplitude_profiles`: Kanalmittelwerte und Kanalstreuungen je Klasse,
  Median über Validierungsfenster. Skala aus den jeweiligen Trainingspaketen.
- `signal_and_timing_overview`: Verteilungen von Paketabstand, Fensterdauer,
  zeitlicher Amplitudenvarianz sowie Zusammenhang von Δt und Amplitudenschritt.
- `preprocessing_smoothness_control`: GJWiFi zusätzlich ohne Hampel-Filter,
  gleiche Fenster und Aufnahme-MinMax-Grenzen. Trainingsstandardisierung je
  Variante separat; Rückgewinnung der ungefilterten Amplitude aus dem
  vorhandenen float16-log1p-Cache. Keine Rekonstruktion aus komplexen Rohdaten.
- `amplitude_probes_and_time_controls`: feste einfache Klassifikatoren,
  strengere Gruppenaufteilungen und die vorhandenen CfC-Zeitkontrollen.

## Vorgehen und Vergleichbarkeit

WISDOM: ursprüngliche 50×50-Arrays und gespeicherte Paketzeiten; 12.285
Trainings- und 1.365 Validierungsfenster. Globale Original-Clippinggrenze aus
der veröffentlichten Aufbereitung bleibt erhalten; sie wurde ursprünglich
auch mit Nicht-Trainingsdaten bestimmt. Kein erneutes Testlesen.

GJWiFi: E1, Manifest des Folds mit äußerer Testperson 01, ausschließlich die
8.347 Trainings- und 2.093 Validierungsfenster von Personen 02–10. Unveränderte
Paper-Amplituden mit Hampel-Filter und Aufnahme-MinMax-Normierung. Der Nenner
der MinMax-Normierung berücksichtigt den vollständigen im Manifest vertretenen
Aufnahmebereich, entsprechend dem vorhandenen Produktionsloader. Ein Fenster
hat etwa 320×90 Werte. Die ersten 20 geladenen GJWiFi-Fenster wurden mit dem
Produktionsloader verglichen: Amplituden exakt gleich, Zeiten innerhalb 1e-7 s.

Von 2.093 GJWiFi-Validierungsfenstern haben 1.922 native Empfangszeitstempel;
171 besitzen aus `bfee_count` bei nominal 320 Hz rekonstruierte Zeiten.
Die Abstandsverteilung, Δt-/Amplitudenanalyse und Gehbeispiele verwenden nur
native Zeiten. Andere Verteilungen und statische Proben verwenden alle
Validierungsfenster. Zeitmerkmale der Probe sind daher teilweise rekonstruiert.

Für Amplitudenvergleichsgrafiken wird jeder Kanal mit Mittelwert und
Standardabweichung sämtlicher Trainingspakete standardisiert. Absolute
Hardware-Amplituden werden nicht gleichgesetzt. Der Glätteindikator ist
die über Kanäle gemittelte quadrierte Paketänderung geteilt durch die mittlere
zeitliche Varianz im Fenster, jeweils in dieser standardisierten Darstellung.
Er hängt auch von Abtastrate, Fensterdauer und Vorverarbeitung ab.

Vier feste ExtraTrees-Proben je Datensatz (128 Bäume, min_samples_leaf=2,
max_features=sqrt, class_weight=balanced, Seed42): Kanalmittelwerte,
Kanalstandardabweichungen, beide zusammen und ausschließlich sieben
Zeitmerkmale (Dauer, Mittelwert/SD/Median/P90/Maximum/CV der Abstände).
Keine Abstimmung anhand der Validierung. Keine Paketfolge in diesen Proben.

Zusätzliche gruppengetrennte Kontrolle ausschließlich für Mittelwert+SD:
WISDOM Leave-One-Location-Out über drei Orte; GJWiFi Leave-One-Subject-Out
über die neun bisherigen Trainingspersonen. Die vorhandenen Train-/Val-Fenster
werden dafür zusammengefasst und neu nach Gruppen getrennt. Kein Zugriff auf
die ursprünglichen Testfenster. WISDOM-Personenlabels sind nicht verlässlich
bekannt. Diese Gruppenprotokolle und die ursprünglichen Splits unterscheiden
sich zwischen Datensätzen und sind kein gemeinsamer Leistungsvergleich.

Die Zeitkontrollen ändern nur den Inferenzinput bei festen Modellgewichten.
WISDOM: echte Δt gegen konstanten Trainingsmittelwert, drei Trainingsseeds,
je drei Verlustmasken; zusätzlich Modelle mit Verlusttraining. GJWiFi:
Verlustlücken geschlossen, natürlicher Jitter erhalten, zehn äußere Testpersonen,
ein Trainingsseed, fünf Masken je Person. Unterschiedliche Kontrollen und
Streuungsquellen; keine direkte Gleichsetzung der Effektgrößen. Ein Inferenz-
Austausch ist kein Ersatz für einen neu trainierten, gepaarten Zeitvergleich.

## Schlussfolgerung und nächster Versuch

Die Daten stützen die Erklärung, dass der bisherige WISDOM-Split bereits
starke aufnahmeabhängige Amplitudensignaturen bietet. Damit besteht wenig
Anreiz, Bewegungsdynamik in physikalischer Zeit auszunutzen. Kurze Fenster
können diesen Effekt begünstigen. Unregelmäßige Paketzeiten allein garantieren
keinen Klassifikationsnutzen. Ein vollständiger kausaler Nachweis liegt nicht vor:
Modellkapazität, Optimierung und Zeitskalierung bleiben mögliche Einflussfaktoren.
Die bereits vorhandene Normierung der Δt auf den Trainingsmittelwert ergab
ebenfalls keinen klaren Vorteil (94,24 % gegenüber 94,53 % Accuracy bei konstant1;
drei Seeds, Validierung, siehe Nachtpaket).

Priorität für einen nächsten neuronalen Versuch: ein ortsgetrennter
WISDOM-Vergleich mit gleich langen Zeitfenstern und zwei gepaarten CfC-Varianten
(echte bzw. konstante Δt); dazu eine einfache Amplitudenreferenz. Dadurch wird
geprüft, ob der fehlende Zeitnutzen auf das bisherige Evaluationsprotokoll
beschränkt ist. Ein solcher neuer Lauf wurde hier nicht gestartet.

## Reproduktion und Rohwerte

```bash
.venv/bin/python scripts/compare_wisdom_gjwifi_time_amplitude.py
```

- `static_probes.csv`: sämtliche Einzelresultate, keine Auswahl bester Gruppen.
- `signal_statistics.json`: deskriptive Kennzahlen und ausgewählte Beispiel-IDs.
- `paired_time_controls.csv`: gepaarte F1-Unterschiede der vorhandenen Zeitkontrollen.
- `wisdom_features.npz`, `gjwifi_features.npz`: statische Merkmale mit Split-,
  Gruppen-, Aufnahme- und Fenster-IDs; keine neuen Testmerkmale.
- `run.log`: Konsolenausgabe der abschließenden Ausführung.

Verwendete frühere Berichte: `results/wisdom/overnight_50x50/RESULTS.md`,
`results/wisdom/time_packet_loss/`,
`results/wisdom/loss_augmented_training/evaluation/`,
`results/gjwifi/packet_loss/e1_t04_seed1/` und
`results/gjwifi/packet_loss/e1_t04_seed1_cfc_compressed_time/`.
