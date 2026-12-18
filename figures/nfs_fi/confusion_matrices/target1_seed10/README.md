# NFS-Fi-Konfusionsmatrizen: Zielperson1, Seed10

Zeilen: tatsächliche Aktivität; Spalten: vorhergesagte Aktivität. Jede Zeile
ist vor der Anzeige-Rundung auf100Prozent normalisiert. Die Diagonale zeigt
den Recall der jeweiligen Klasse. Nullwerte bleiben leer, positive Werte
unter1Prozent stehen als `<1`, alle anderen als gerundete Prozentwerte.
Gemeinsame Farbskala0–100Prozent für alle Matrizen.

Alle vier Modelle verwenden Mean Pooling und kein Zeit-Embedding. CfC erhält
echte verbleibende Zeitabstände. Mit Verlusttraining bedeutet die zuletzt
durchgeführte Augmentierung im Vortraining, Fine-Tuning und Quell-Replay mit
0/20/50/70Prozent zufälligen bzw. zusammenhängenden Ausfällen.

| Modell | Kein Zusatzverlust |50% zufällig |90% zufällig |50% Block |90% Block |
|---|---|---|---|---|---|
| GRU ohne Verlusttraining |[PDF](gru_clean/clean_00.pdf)|[PDF](gru_clean/iid_50.pdf)|[PDF](gru_clean/iid_90.pdf)|[PDF](gru_clean/block_50.pdf)|[PDF](gru_clean/block_90.pdf)|
| GRU mit Verlusttraining |[PDF](gru_augmented/clean_00.pdf)|[PDF](gru_augmented/iid_50.pdf)|[PDF](gru_augmented/iid_90.pdf)|[PDF](gru_augmented/block_50.pdf)|[PDF](gru_augmented/block_90.pdf)|
| CfC ohne Verlusttraining |[PDF](cfc_clean/clean_00.pdf)|[PDF](cfc_clean/iid_50.pdf)|[PDF](cfc_clean/iid_90.pdf)|[PDF](cfc_clean/block_50.pdf)|[PDF](cfc_clean/block_90.pdf)|
| CfC mit Verlusttraining |[PDF](cfc_augmented/clean_00.pdf)|[PDF](cfc_augmented/iid_50.pdf)|[PDF](cfc_augmented/iid_90.pdf)|[PDF](cfc_augmented/block_50.pdf)|[PDF](cfc_augmented/block_90.pdf)|

Ohne Zusatzverlust wird jede der1057 Testsequenzen einmal bewertet. Bei
Verlustbedingungen sind drei identische Masken101/102/103 über Modelle hinweg
verwendet; die Klassenzählungen werden über diese Masken summiert und danach
zeilenweise normalisiert. Weil die Klassenanzahl bei allen Masken gleich ist,
entspricht dies dem Mittel der drei zeilennormalisierten Matrizen. Die3171
Maskenauswertungen sind keine3171 unabhängigen Testaufnahmen. Erster und
letzter Paketindex bleiben erhalten; tatsächlicher Verlust kann bei kurzen
Sequenzen niedriger ausfallen.90Prozent war nicht Teil der Trainingsaugmentierung.

Alle PDFs16cm breit, Computer Modern Roman12pt. Keine PNG-Dateien.
Die Prozentwerte und Rohzählungen sowie Precision/Recall/F1 je Klasse liegen
unter `results/nfs_fi/confusion_matrices/target1_seed10/`; Support wird als Zahl
einzigartiger Testsequenzen und zusätzlich als Zahl der Maskenauswertungen
ausgewiesen. Manifest enthält Quellenhashes und Genauigkeiten.

Erzeugung: `data/processed/wimans/env/bin/python scripts/plot_nfsfi_confusion_matrices.py`.

Grenzen: ein Trainingsseed/eine Zielperson, explorativ zuvor betrachteter Test,
beibehaltene offizielle Domain-Normalisierung vor dem Split. Keine neue
Modellwahl, keine zusätzlichen Trainings durch die Plot-Erzeugung.
