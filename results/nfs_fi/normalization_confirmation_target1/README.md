# Sequenznormierte Amplituden: Wiederholung über drei Seeds

Unveränderter Versuch aus `../normalized_amplitude_target1_seed10`, ergänzt
um Seeds11 und12. Drei Modelle je Seed: GRU ohne explizite Zeitinformation,
CfC mit echten und CfC mit konstanten direkten Zeitabständen. Seed10 mit
allen drei vorhandenen Ergebnissen wird nach Protokoll-/Splitprüfung
wiederverwendet. Sechs neue Trainings, neun Ergebnisse insgesamt.

Keine neue Normalisierung und keine neue Hyperparametersuche: ausschließlich
117 Amplitudenmerkmale, je eigener gültiger Sequenz/Subcarrier Mittelwert0
und Populations-SD1. SD<=1e-8 ergibt einen Nullkanal; Padding wird ausgeschlossen
und anschließend -1. Keine Labels, RSSI, Phase oder16-Zeit-Embeddingmerkmale.
Keine Amplitudendifferenzen, kein Vorzeichen und kein künstlicher Paketverlust.

Zielperson1; unveränderte Splits Quell4710train/543val, Ziel240train/60val/
1057test, Replay600. Je50 PT-/200 FT-Epochen; Mean Pooling, Hidden64,
CfC-Backbone128. PT: GRU lr0,001/WD0,01; CfC lr0,0001/WD0,001.
FT wie zuvor MLP lr0,003, zeitliche Zelle lr0,0009, WD0,001,
eingefrorene Projektion/Klassifikator. Checkpointwahl nach minimalem
Quell- bzw. Zielvalidierungsverlust, Zieltest nach FT-Auswahl.

Die konstante Zellzeit ist der Mittelwert positiver Intervalle im festen
Quelltraining, erster/padding Abstand0. Gleiche Initialgewichte und
Signalmerkmale innerhalb jedes neuen CfC-Paars werden über Vollzustands-
und Shared-Hashes sowie Feature-/Split-Konfiguration geprüft. Zwischen Seeds
werden natürlich unterschiedliche Initialisierungen verwendet.

`summary.json`: Einzelresultate einschließlich gewählter PT-Checkpoints,
Mittelwert/Stichproben-SD über Seeds für jede Modellbedingung und gepaarte
Differenz CfC echt minus konstant. Unvollständige Gruppen sind mit ihrer
Anzahl markiert. Diese SD beschreibt Initialisierungsvariation, keine
Personenvariation und kein Konfidenzintervall.

```bash
cat results/nfs_fi/normalization_confirmation_target1/queue_status.json
tail -f results/nfs_fi/normalization_confirmation_target1/seed_11_gru.log
tail -f results/nfs_fi/normalization_confirmation_target1/seed_11_cfc_real.log
tail -f results/nfs_fi/normalization_confirmation_target1/seed_11_cfc_constant.log
```

Queue: `scripts/queue_nfsfi_normalization_confirmation.py`. Aktuelles Log
steht in der Statusdatei. `STOP_AFTER_CURRENT` verhindert weitere Starts;
angefangene Trainings werden nicht überschrieben. GPU-Allocator40Prozent,
Start ab3GiB frei, Diskreserve1GiB; keine zusätzlichen Downloads.

Ausgangsresultate Seed10: GRU69,25%, CfC echt65,85%, CfC konstant70,01%
Zieltestaccuracy. Die zusätzlichen Seeds prüfen deren Reproduzierbarkeit;
ein besserer Zeitnutzen ist nicht vorgegeben oder garantiert.

Grenzen: weiterhin nur eine Zielperson, wiederholt betrachteter explorativer
Test und offizielle Vorverarbeitung. Dies ist keine Bestätigung auf einem
neuen unberührten Testbestand. Die früheren370-Merkmal-Modelle sind kein
kontrollierter unnormierter Amplitudenvergleich. Vollständige Fensterstatistik
ist offline verfügbar, vor Fensterabschluss aber nicht kausal nutzbar.
