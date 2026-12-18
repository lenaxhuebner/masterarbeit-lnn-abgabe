# NFS-Fi: CfC mit AutoNCP und LTC, Amplitude versus Amplitudendifferenz

Zielperson 1, Seeds10/11/12, identischer gespeicherter Split. Vier Bedingungen:

| Modell | Eingabe |
|---|---|
| CfC mit AutoNCP | Veröffentlichte Amplituden,117 Merkmale |
| CfC mit AutoNCP | Amplitudendifferenzen,117 plus Nullkanal |
| LTC | Veröffentlichte Amplituden,117 Merkmale |
| LTC | Amplitudendifferenzen,117 plus Nullkanal |

Unveränderte Amplituden behalten die ursprüngliche offizielle Skalierung bei. Keine zusätzliche Z-Score-Normalisierung. Differenzen sind Änderungen zwischen benachbarten Paketen, erster Vektor null, keine Division durch Zeit. In keiner Bedingung RSSI, Phase, Zeit-Embedding oder Paketverlustaugmentation.

## Vergleichbarer Modellrahmen

Derselbe Paket-MLP input->128->64, Mean-Pooling über gültige Pakete, bisheriger64->32->32->10-Kopf. Während der Anpassung bleiben Projektions- und Klassifikationskopf wie bisher eingefroren; MLP und Rekurrenz werden trainiert.

AutoNCP: offizielle ncps.WiredCfCCell,128 Zustandsneuronen,64 Motor-Ausgabemerkmale, feste Verdrahtung seed22222, sparsity_level0,2. Die Motorneuronen sind hier Merkmale für den gemeinsamen Klassifikationskopf und nicht direkt Klassenlogits. Wie im offiziellen ncps-Code sind ff1/ff2 maskiert, die Zeit-Gate-Projektionen innerhalb der Teilzellen bleiben dicht.

LTC: offizielle ncps.LTCCell,64 Zustände, FullyConnected,6 ODE-Unterschritte, positive Parameter über Softplus. Affine Eingangstransformation; keine affine Zell-Ausgangstransformation, damit keine ungenutzten Ausgangsparameter entstehen. Der rohe64-dimensionale Zustand wird gemittelt. Gespeicherte native Abstände in Sekunden, erster Abstand0; intern clamp_min1e-6 gegen Division durch null. Checkpointing je Zeitschritt spart Speicher und erhält vollständige Gradienten, keine Sequenzkürzung.

## Parameterzahlen

| Modell/Eingabe | Registriert inkl. fester Masken | Trainierbar vor FT | Strukturell unmaskiert trainierbar |
|---|---:|---:|---:|
| NCP/Amplitude | 83.903 | 72.590 | 70.536 |
| NCP/Differenz | 84.031 | 72.718 | 70.664 |
| LTC/Amplitude | 68.106 | 59.914 | 59.914 |
| LTC/Differenz | 68.234 | 60.042 | 60.042 |

Masken sind feste, nicht trainierbare Parameter. Die unmaskierte Zahl zieht maskierte ff1/ff2-Koeffizienten ab; sie ist keine Zählung aktuell von Daten aktivierter Neuronen. Der Nullkanal in der bisherigen Differenzdarstellung führt zu128 zusätzlichen MLP-Koeffizienten ohne Eingangssignal; wie bei bisherigen Vergleichen beibehalten. Kein exakt parameterbudgetgleicher Modellvergleich.

## Training und Auswahl

Je Bedingung Faktoren0,3/1/3 auf PT-Lernrate0,0001 sowie FT-MLP0,003 und FT-Rekurrenz0,0009. Weight Decay PT/FT0,001 bleibt fest. Je Kandidat50 Epochen Vortraining und200 Epochen Anpassung. Quellvalidierung wählt den PT-Checkpoint, Zielvalidierung den FT-Checkpoint und die Lernrate.

Zwölf Suchläufe mit Seed10 ohne Test-DataLoader. Alle vier Entscheidungen werden vor neuer Testauswertung in selection.json gespeichert. Danach Test der ausgewählten Seed10-Checkpoints und acht Trainingswiederholungen für Seeds11/12 mit festgehaltenen Einstellungen. Insgesamt20 Trainingsläufe und12 finale Testergebnisse.

Bekannter explorativer Testsplit, nur eine Zielperson,60 Zielvalidierungsaufnahmen, begrenzte LR-Suche. Seed10 wurde zur Auswahl verwendet. Feste NCP-Verdrahtung über Trainingsseeds; keine Untersuchung der Verdrahtungsunsicherheit. Gleiche Kandidaten-/Epochenzahl, keine gleiche Rechenzeit oder Modellgröße. Vorhandene dichte CfC-/GRU-Ergebnisse sind Referenzen. Unterschiede isolieren weder Zeitnutzen noch Kontinuität als alleinige Ursache.

## Warteschlange

Startet erst nach erfolgreichem Abschluss von cfc_gate_ablation_differences (18 finale Ergebnisse). GPU-Läufe seriell,3 GiB freie VRAM- und1 GiB Plattenreserve. Andere Trainings werden nicht angehalten. queue_status.json zeigt aktuelle Aufgabe und Epochenlog; queue.log meldet Start/Abschluss. Suchlogs search_00.log bis search_11.log, anschließend evaluate_00.log bis evaluate_03.log, repeat_00.log bis repeat_07.log. STOP_AFTER_CURRENT verhindert den nächsten Auftrag.

summary.json enthält Mittelwert und Stichproben-SD je Bedingung über Trainings-Seeds sowie gepaarte Unterschiede zwischen Differenz- und Amplitudendarstellung. Während des Laufs sind Gruppen unvollständig. provenance in protocol.json und source_snapshot; vorab geprüfte Eigenschaften in preflight.json.
