# EHUNAM-Readout für NFS-Fi

Aus `configs/ehunam/final_mlp_cfc_fixed_lr_loso_seeds123_settings.json`
und den Methoden `_summarize_sequence` in `src/models/lstm.py` und
`src/models/cfc.py` wurde `last_attention_max_attention_std` übernommen:

1. Letzter gültiger Hidden State.
2. Gelernter Attention-Mittelwert; Linear(64,1), maskierte Softmax über Zeit.
3. Komponentenweises Maximum über gültige Hidden States.
4. Attention-gewichtete Standardabweichung um denselben Mittelwert,
   `sqrt(sum_t attention_t * (h_t - mean)^2 + 1e-8)`.

Die vier Vektoren werden verkettet (256 statt 64 Merkmale). Kein einfacher
arithmetischer Mittelwert, keine Stichprobenkorrektur der Varianz. Padding
bekommt exakt Attention-Gewicht null und wird vom Maximum ausgeschlossen.

Übertragen wird der Readout; der NFS-Fi-Kopf bleibt strukturell erhalten,
mit verbreitertem ersten Projektionslayer 256->32 statt 64->32. Nicht der
gesamte EHUNAM-Klassifikator wird übernommen. Zusätzliche Parameter: 6.209
je Modell (6.144 in der Projektion, 65 Attention). Insgesamt GRU 90.379,
CfC 114.955 Parameter. Gemeinsame Anfangsgewichte einschließlich der
erweiterten Projektion und Attention sind identisch und hashgeprüft.

Zwei neue Läufe mit Seed 10: GRU PT-Lernrate 0,001 / Weight Decay 0,01;
CfC PT-Lernrate 0,0001 / Weight Decay 0,001. Je 50 PT- und 200 FT-Epochen.
Splits, native Zeitabstände, Replay und Klassenauswahl wie in
`../readout_comparison_seed10`. FT: MLP-Lernrate 0,003, rekurrente Zelle
und Attention 0,0009, Weight Decay 0,001. Projektion und Klassifikator
werden beim FT eingefroren; Attention wird weiter optimiert.

Checkpoint-Auswahl nach minimalem Quell- bzw. Zielvalidierungsverlust,
Zieltest erst nach Auswahl des FT-Checkpoints. Keine Testschwelle.

`readout_preflight.json`: exakter Formelvergleich mit der direkt aus dem
EHUNAM-LSTM-Quelltext geladenen Methode, Padding-Invarianz, Batch-/Einzel-
Übereinstimmung, endliche Gradienten, Gradienten für Attention und alle
gültigen Eingabezeitpunkte. Originaldaten erneut hash-/zeitgeprüft.

Start: `data/processed/wimans/env/bin/python -u scripts/queue_nfsfi_ehunam_readout.py`

Fortschritt:

```bash
cat results/nfs_fi/ehunam_readout_seed10/queue_status.json
tail -f results/nfs_fi/ehunam_readout_seed10/gru_summary.log
tail -f results/nfs_fi/ehunam_readout_seed10/cfc_summary.log
```

`STOP_AFTER_CURRENT` verhindert den nächsten Lauf. Keine vorhandenen
Resultate werden überschrieben. Einschränkungen: ein Seed/eine Zielperson,
wiederverwendeter Testsplit, offizielle Normalisierung vor dem Split,
unterschiedliche Hyperparametersuchbudgets. Der Readout-Vergleich ändert
auch die Parameterzahl und isoliert nicht allein den Effekt von Max/Std.
