# Synthetische Toy-Datensätze und Experimente

Die folgenden Beispiele beschreiben Datenerzeugung, Training und Auswertung
für die synthetischen Zeitreihen. Die Projektstruktur und die Vorbereitung
der realen Datensätze stehen in der [Projekt-README](../README.md).
Die Befehle verwenden den Interpreter unter Linux. In Windows PowerShell
entspricht ihm `.\.venv\Scripts\python.exe`.

## Toy-Datensatz

Der Toy-Datensatz erzeugt synthetische multivariate Zeitreihen mit unregelmäßiger
Abtastung.

## Klassen

- standing
- walking slow
- walking fast
- running
- stairs up
- stairs down

## Datenformat

Der Generator speichert `data/processed/toy/toy_dataset.npz` mit folgenden Arrays:

- `times`: `(n_samples, seq_len)`
- `delta_times`: `(n_samples, seq_len)`
- `signals`: `(n_samples, seq_len, 6)`
- `lengths`: `(n_samples,)`
- `labels`: `(n_samples,)`
- `channel_names`: `sensor_1`, `sensor_2`, ..., `sensor_6`

`delta_times` beschreibt die Zeitabstände zwischen Messpunkten. Der erste Wert
jedes Samples ist `0`, weil es dort noch keinen vorherigen Messpunkt gibt.
`lengths` gibt an, wie viele Einträge pro Signal echte Messpunkte sind. Bei
variablen Sequenzlängen werden die restlichen Positionen nur für gemeinsame
ML-Batches aufgefüllt und von den Modellen ignoriert.

## Nutzung

```sh
.venv/bin/python src/data/toy/generate.py
```

Oder aus Python:

```python
from src.data.toy.generate import generate_dataset

dataset = generate_dataset(seed=42)
signals = dataset["signals"]
delta_times = dataset["delta_times"]
labels = dataset["labels"]
```

Standardmäßig werden die Klassen balanciert erzeugt. Mit `seed` sind die
Samples reproduzierbar.

Eine stärker unregelmäßige Variante kann separat erzeugt werden:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode strong_irregular
```

Das Skript speichert dann:

```text
data/processed/toy/toy_dataset_strong_irregular.npz
```

Diese Variante enthält größere Lücken zwischen einzelnen Messpunkten und
eine deutlich höhere Streuung der `delta_times`. Die Gesamtdauer
ergibt sich direkt aus den gezogenen Zeitabständen.

Eine separate Strong-Irregular-Variante mit einer festen Dauer von exakt
3 Sekunden und einer variablen Anzahl an Messpunkten wird so erzeugt:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode strong_irregular_fixed_duration --duration-seconds 3
```

Das Skript speichert sie ohne Überschreiben des bisherigen Datensatzes unter:

```text
data/processed/toy/toy_dataset_strong_irregular_3s.npz
```

Die weniger stark unregelmäßige Variante mit derselben festen Dauer wird
separat erzeugt:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode irregular_fixed_duration --duration-seconds 3
```

Sie wird unter `data/processed/toy/toy_dataset_irregular_3s.npz` gespeichert.

Als reguläre Referenz kann ein Datensatz mit exakt 3 Sekunden Dauer und 45
gleichmäßig verteilten Messpunkten erzeugt werden:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode regular_fixed_duration --duration-seconds 3
```

Er wird separat unter `data/processed/toy/toy_dataset_regular_3s.npz` gespeichert.
Die 45 Messpunkte liegen in derselben Größenordnung wie die 39 bis 52 Punkte
der moderat unregelmäßigen Variante.

Eine stärker verrauschte reguläre Variante wird mit einer dreifach höheren
Standardabweichung des Gauss-Rauschens erzeugt:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode regular_fixed_duration --duration-seconds 3 --noise-std 0.3
```

Sie wird getrennt unter
`data/processed/toy/toy_dataset_regular_3s_noise0p3.npz` gespeichert. Der
Standarddatensatz verwendet `noise_std=0.1`. Zeitpunkte, Labels und
Grundsignale bleiben bei gleichem Seed vergleichbar.

Eine schwierigere Variante enthält zusätzlich leichte Unterschiede zwischen
den einzelnen 3-Sekunden-Windows derselben Klasse:

```sh
.venv/bin/python src/data/toy/generate.py --sampling-mode regular_fixed_duration --duration-seconds 3 --noise-std 0.3 --sample-variation
```

Sie wird als
`data/processed/toy/toy_dataset_regular_3s_variable_noise0p3.npz` gespeichert.
Pro Window variieren Frequenz um bis zu 10 %, Amplitude um bis zu 15 %, Trend
um bis zu 0.03 sowie Startphase und Kanaloffsets. Die regulären Zeitpunkte,
die Dauer von 3 Sekunden und die Klassenparameter als Grundstruktur bleiben
erhalten.

### Frequenz-Datensatz mit Sinuskurven

Ein zusätzlicher Kontroll-Datensatz besteht aus eindimensionalen Sinuskurven
mit identischer Amplitude und sechs unterschiedlichen Frequenzen:

```sh
.venv/bin/python -m src.data.toy.generate_frequency
```

Der Datensatz wird unter
`data/processed/toy/frequency/toy_dataset_sine_frequency_strong_irregular_3s.npz`
gespeichert. Jede Sequenz dauert exakt 3 Sekunden und wird unabhängig mit
stark unregelmäßigen Messzeitpunkten abgetastet. Dabei werden auch gezielt
längere Messpausen erzeugt. Dadurch besitzen die
Sequenzen unterschiedlich viele gültige Messpunkte. Die Verteilung der
Zeitabstände ist für alle Frequenzklassen gleich, sodass die Sequenzlänge
keinen beabsichtigten Klassenhinweis darstellt. Standardmäßig werden 600
balancierte Samples mit Amplitude 1 und den Frequenzen 0.5, 0.75, 1.0, 1.25,
1.5 und 2.0 Hz erzeugt. Der Ausgangsdatensatz enthält kein Messrauschen.

Eine noch stärker unregelmäßige Variante verwendet Zeitabstände zwischen
`0.005` und `0.8` Sekunden und erzeugt mit einer Wahrscheinlichkeit von `20 %`
gezielt lange Messpausen:

```sh
.venv/bin/python -m src.data.toy.generate_frequency --sampling-strength extreme --output data/processed/toy/frequency/toy_dataset_sine_frequency_extreme_irregular_3s.npz
```

Der bisherige Strong-Irregular-Datensatz wird dabei nicht überschrieben.

Die Darstellungen auf der realen Zeitachse und über dem Messindex werden mit
demselben Visualisierungsskript erzeugt:

```sh
.venv/bin/python -m src.visualization.toy --frequency-only --frequency-dataset data/processed/toy/frequency/toy_dataset_sine_frequency_extreme_irregular_3s.npz
```


Die Frequenzklassen, ihre unabhängigen Messzeitpunkte sowie die Verteilungen
der Zeitabstände und Sequenzlängen werden gemeinsam visualisiert mit:

```sh
.venv/bin/python -m src.visualization.toy --frequency-only
```

Die Abbildungen werden unter
`figures/toy/frequency/toy_dataset_sine_frequency_strong_irregular_3s.pdf`
und
`figures/toy/frequency/toy_dataset_sine_frequency_strong_irregular_3s_measurement_index.pdf`
gespeichert. Die zweite Darstellung verwendet dieselben Beispielsignale und
trägt ihre Werte statt gegen die reale Zeit gegen den Messindex auf.

### Zeitkritischer Kontroll-Datensatz

Der separate Kontroll-Datensatz untersucht, ob ein Modell die expliziten
Zeitabstände tatsächlich nutzen kann:

```sh
.venv/bin/python -m src.data.toy.generate_time_critical
```

Er wird unter
`data/processed/toy/time_critical/toy_dataset_time_critical.npz` gespeichert.
Jede synthetische Grundbewegung kommt in sechs Geschwindigkeitsklassen vor.
Die Sensorwerte, Reihenfolge und Sequenzlänge sind innerhalb dieser Gruppe
exakt gleich; nur `times` und `delta_times` unterscheiden sich. Ein LSTM ohne
Zeitabstände erhält deshalb keine klassenrelevante Information, während
CfC-Modelle die Bewegungsgeschwindigkeit aus `delta_times` ableiten können.
`signal_group_ids` kennzeichnet die zusammengehörigen Zeitvarianten. Beim
Erzeugen werden komplette Gruppen reproduzierbar demselben Train-, Validation-
oder Testsplit zugeordnet. Der Datensatz speichert dafür `split_assignments`
sowie `train_indices`, `validation_indices` und `test_indices`. Die Aufteilung
enthält 70 % Training, 15 % Validation und 15 % Test. Die Trainingsroutine
erkennt diese Metadaten automatisch; bei allen anderen Datensätzen bleibt die
bisherige zufällige Aufteilung pro Seed bestehen.

Eine zweite, weniger strikte Variante gibt auch Modellen ohne explizite
Zeitabstände eine Lernmöglichkeit:

```sh
.venv/bin/python -m src.data.toy.generate_time_critical --signal-cue-strength 0.08
```

Sie wird als
`data/processed/toy/time_critical/toy_dataset_time_critical_weak_signal_cues.npz`
gespeichert. Leichte, zwischen den Samples überlappende Unterschiede der
Kanalverhältnisse liefern einen schwachen Hinweis auf die Klasse. Die deutlich
getrennten `delta_times` bleiben jedoch die primäre Klasseninformation.

Beide zeitkritischen Varianten werden mit demselben Layout visualisiert:

```sh
.venv/bin/python -m src.visualization.toy --time-critical-only
```

Die PDF-Abbildungen werden unter `figures/toy/time_critical/` gespeichert. Sie
zeigen ein gepaartes Beispiel über dem Messindex und der realen Zeitachse,
die Abweichungen zwischen den Signalvarianten sowie die Verteilungen der
klassenspezifischen Zeitabstände.

CfC AutoNCP und LSTM werden mit jeweils etwa 20.000 Parametern, drei Seeds,
maximal 100 Epochen und Early Stopping anhand des Validation-Loss trainiert:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings configs/toy/time_critical/strict/parameter_budget_20k_settings.json
.venv/bin/python -m src.experiments.toy.run config --settings configs/toy/time_critical/weak_signal_cues/parameter_budget_20k_settings.json
```

Die Ergebnisse liegen unter `results/toy/time_critical/strict/runs/` und
`results/toy/time_critical/weak_signal_cues/runs/`.

Die Modellvergleiche, Confusion Matrices und Trainingskurven werden mit den
allgemeinen Analyse-Skripten erzeugt:

```sh
.venv/bin/python -m src.analysis.plot_model_comparison time_critical_strict
.venv/bin/python -m src.analysis.plot_model_comparison time_critical_weak_signal_cues
.venv/bin/python -m src.analysis.plot_confusion_matrices time_critical_strict --overwrite
.venv/bin/python -m src.analysis.plot_confusion_matrices time_critical_weak_signal_cues --overwrite
.venv/bin/python -m src.analysis.plot_training_curves time_critical_strict --models cfc_autoncp lstm --seed 1
.venv/bin/python -m src.analysis.plot_training_curves time_critical_weak_signal_cues --models cfc_autoncp lstm --seed 1
```

Alle Abbildungen werden unter `figures/toy/time_critical/results/` als PDF
gespeichert.

Alle finalen Modelle werden auf dieser Variante mit folgendem Befehl trainiert:

```sh
.venv/bin/python -m src.experiments.toy.run final --dataset data/processed/toy/toy_dataset_regular_3s_noise0p3.npz --results-dir results/toy/runs/regular_3s_noise0p3_final
```

Alle finalen Modelle können mit ihren gespeicherten Einstellungen auf diesem
Datensatz trainiert werden:

```sh
.venv/bin/python -m src.experiments.toy.run final
```

Die Einzelläufe werden unter `results/toy/runs/regular_3s_final/` gespeichert.

### Gemeinsame Samplingfunktion

Die unregelmäßigen Zeitstempel werden in
`src/data/toy/sampling.py` durch dieselbe Funktion erzeugt:

```python
from src.data.toy.sampling import irregular_time

# Feste Anzahl, weniger stark unregelmaessig
times = irregular_time(seq_len=100, strength="moderate")

# Feste Anzahl, stark unregelmaessig
times = irregular_time(seq_len=100, strength="strong")

# Feste Dauer, weniger stark unregelmaessig
times = irregular_time(duration_seconds=3.0, strength="moderate")

# Feste Dauer, stark unregelmaessig
times = irregular_time(duration_seconds=3.0, strength="strong")
```

Es muss genau einer der Parameter `seq_len` oder `duration_seconds` angegeben
werden:

- `seq_len` legt die Anzahl der Messpunkte fest. Die Gesamtdauer kann variieren.
- `duration_seconds` legt die Gesamtdauer fest. Die Anzahl der Messpunkte kann
  variieren.
- `strength="moderate"` verwendet die bisherige, weniger starke
  Unregelmäßigkeit.
- `strength="strong"` erzeugt eine größere Streuung und zusätzliche lange
  Messpausen.

Die zugehörigen Verteilungsparameter sind in `SAMPLING_PARAMETERS` in
`src/data/toy/sampling.py` gebündelt.

Die regelmäßigen Zeitstempel benötigen keine Zufallsverteilung und werden
deshalb separat erzeugt:

```python
from src.data.toy.sampling import regular_time

times = regular_time(seq_len=45, duration_seconds=3.0)
```

Die drei 3-Sekunden-Datensätze können mit demselben Klassenplot-Layout
visualisiert werden:

```sh
.venv/bin/python -m src.visualization.toy --fixed-duration-only
```

Die Abbildungen werden als PDF unter `figures/toy/fixed_duration_3s/` gespeichert.
Für den regulären, den irregulären und den stark irregulären
Datensatz wird mit derselben Funktion und demselben Layout wie bisher ein
Klassenplot erzeugt. Zusätzlich vergleicht eine gemeinsame Abbildung im
Aufbau des bisherigen Irregularity-Plots die
`delta_t`-Verteilungen, die Messzeitpunkte und ein kontinuierlich dargestelltes
Sinus-Referenzsignal mit irregulärer und stark irregulärer Abtastung. Die
kontinuierliche Kurve wird für die digitale Darstellung auf einem sehr dichten
Raster ohne sichtbare Messmarker gezeichnet. Der Schalter verhindert, dass die
bisherigen Abbildungen dabei neu erzeugt oder überschrieben werden.

## Interpolierter Datensatz

Für die GRU-Baseline mit regulärem Sampling kann aus dem irregular Toy-
Datensatz ein linear interpolierter Datensatz erzeugt werden:

```sh
.venv/bin/python -m src.data.toy.interpolate
```

Das Skript speichert:

```text
data/processed/toy/toy_dataset_interpolated.npz
```

Der interpolierte Datensatz hat dieselben Keys und Shapes wie der originale
Datensatz, aber die Zeitpunkte liegen pro Sample auf einem regulären Raster.

Auch die stärker unregelmäßige Variante kann interpoliert werden:

```sh
.venv/bin/python -m src.data.toy.interpolate \
  --input data/processed/toy/toy_dataset_strong_irregular.npz \
  --output data/processed/toy/toy_dataset_strong_irregular_interpolated.npz
```

## Visualisierung

```sh
.venv/bin/python -m src.visualization.toy
```

Das Skript speichert die Beispielplots als vektorbasierte PDF-Dateien unter
`figures/toy/`, sodass sie direkt für die Thesis verwendet werden können.

Erzeugte Standardplots:

- `toy_dataset_class_examples.pdf`: ein Beispiel pro Aktivitätsklasse
- `toy_dataset_delta_times.pdf`: Verteilung der unregelmäßigen Zeitabstände
- `toy_dataset_sampling_comparison.pdf`: Vergleich regulärer und unregelmäßiger Abtastung
- `toy_dataset_interpolation_example.pdf`: Vergleich von originaler Zeitachse, GRU-Annahme und Interpolation
- `toy_dataset_irregularity_comparison.pdf`: Vergleich der bisherigen und stärker unregelmäßigen Zeitabstände

## Experimente

Die zentralen Modellläufe stehen in `src/experiments/toy/run.py`.
Standardmäßig werden drei Seeds genutzt: `1`, `2`, `3`.

CfC auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_cfc_experiment; run_cfc_experiment()"
```

Der aktuelle finale CfC-Standard nutzt:

```text
hidden_size = 32
num_layers = 2
activation = relu
learning_rate = 7e-4
```

Die Auswahl ist dokumentiert in:

```text
configs/toy/final/final_cfc_settings.json
```

Vereinfachter LNN-Prototyp auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_lnn_experiment; run_lnn_experiment()"
```

Offizielles LTC-Modell aus `ncps` auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_ltc_experiment; run_ltc_experiment()"
```

Das offizielle Modell verwendet `ncps.torch.LTCCell` und entfaltet die
LTC-Differentialgleichung standardmäßig mit `ode_unfolds=6`. Der bisherige
`lnn`-Lauf bleibt davon getrennt und bezeichnet weiterhin den vereinfachten
LTC-Prototyp.

GRU-Baseline auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_gru_baseline; run_gru_baseline()"
```

LSTM-Baseline auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_lstm_baseline; run_lstm_baseline()"
```

Das LSTM verarbeitet wie die GRU direkt die sechs Sensorkanäle und verwendet
keine vorgeschaltete Merkmalsextraktion. Die Standardkonfiguration nutzt
`hidden_size=32` und zwei LSTM-Schichten. Sie besitzt 13.766 trainierbare
Parameter. Für den aktuellen Vergleich wird damit dieselbe Hidden Size wie
bei CfC, LTC und CNN-LSTM verwendet. Ein separater späterer Vergleich kann
die Hidden Sizes stattdessen anhand einer gleichen Parameterzahl festlegen.
Die GRU-Implementierung und ihre bisherigen Ergebnisse bleiben als
zusätzliche historische Baseline erhalten.

CNN-LSTM-Hybridmodell auf dem irregular Toy-Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_cnn_lstm_experiment; run_cnn_lstm_experiment()"
```

Das Hybridmodell kombiniert zwei eindimensionale Faltungsschichten mit einem
LSTM und einem linearen Klassifikationskopf. Die CNN-Schichten extrahieren
lokale Muster aus benachbarten Messpunkten; das LSTM modelliert anschließend
ihre zeitliche Abfolge. Die Standardkonfiguration nutzt 32 CNN-Kanäle,
Kernelgröße 3, zwei LSTM-Schichten und `hidden_size=32`. Sie besitzt 20.806
trainierbare Parameter. Gepaddete Werte werden vor und zwischen den
Faltungsschichten maskiert und vom gepackten LSTM ignoriert.

Wie die GRU verarbeitet das CNN-LSTM die Reihenfolge der Messwerte, verwendet
aber `delta_times` nicht explizit. Für irreguläre Daten sollte deshalb
zusätzlich eine Variante auf dem regelmäßig interpolierten Datensatz
untersucht werden.

GRU-Baseline auf dem gespeicherten interpolierten Datensatz:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_gru_interpolated_baseline; run_gru_interpolated_baseline()"
```

Alle Standardexperimente:

```sh
.venv/bin/python -c "from src.experiments.toy.run import run_all_default_experiments; run_all_default_experiments()"
```

Vergleich von LTC, CfC, CfC AutoNCP und LSTM mit jeweils ungefähr 20.000
trainierbaren Parametern:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings configs/toy/parameter_budget/parameter_budget_20k_settings.json
```

Die zugehörigen Modellgrößen und Trainingsparameter stehen in
`configs/toy/parameter_budget/parameter_budget_20k_settings.json`.

Der gleiche Parametervergleich mit 25 % der Trainingsdaten und ohne LTC wird
mit einer eigenen Konfiguration gestartet:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings results/toy/archive/train25pct/settings/parameter_budget_20k_train25pct_settings.json
```

Die zusätzliche CfC-Ablation verteilt das gleiche Parameterbudget auf ein
kleineres Backbone mit 32 Einheiten und einen größeren Hidden State mit 54
Dimensionen:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings results/toy/archive/train25pct/settings/parameter_budget_20k_train25pct_cfc_backbone32_settings.json
```

Die mittlere CfC-Ablation verwendet 64 Backbone-Einheiten und eine Hidden Size
von 27:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings results/toy/archive/train25pct/settings/parameter_budget_20k_train25pct_cfc_backbone64_settings.json
```

Der LTC-Versuch mit ungefähr 20.000 Parametern und 25 % der Trainingsdaten
wird separat gestartet:

```sh
.venv/bin/python -m src.experiments.toy.run config --settings results/toy/archive/train25pct/settings/parameter_budget_20k_train25pct_ltc_settings.json
```

Die detaillierten Ergebnisdateien werden unter `results/toy/runs/` gespeichert.
Pro Seed entstehen eine History-CSV, eine Summary-JSON und ein Checkpoint des
besten Validation-Modells.

Neue Experimentläufe wählen den Checkpoint anhand des niedrigsten
Validation-Loss. Early Stopping beobachtet ebenfalls den Validation-Loss.
Accuracy und Macro-F1 werden weiterhin für jede Epoche und für das Testset
dokumentiert. Der Trainings-Loss bleibt Cross-Entropy; das Testset wird erst
nach der Checkpoint-Auswahl ausgewertet.

## Ergebnisübersicht

Die kompakte Vergleichstabelle wird aus den neuesten passenden Multi-Seed-
Summaries erzeugt:

```sh
.venv/bin/python src/analysis/summarize_results.py
```

Ausgaben:

```text
results/toy/model_comparison_summary.csv
results/toy/model_comparison_summary.md
```

Accuracy und Macro-F1 werden gemeinsam mit einem Skript dargestellt. Als
Ergebnisgruppe stehen `final`, `strong_irregular`, `regular_3s`,
`regular_3s_noise0p3`, `regular_3s_variable_noise0p3`,
`regular_3s_variable_noise0p3_100epochs`,
`regular_3s_train25pct` und `regular_3s_train25pct_20epochs` zur Auswahl:

```sh
.venv/bin/python -m src.analysis.plot_model_comparison regular_3s
```

Die Confusion-Matrizen werden getrennt davon erzeugt:

```sh
.venv/bin/python -m src.analysis.plot_confusion_matrices regular_3s
```

Trainings- und Validierungskurven für Loss und Accuracy werden aus den
gespeicherten History-Dateien erzeugt. Standardmäßig wird Seed 1 dargestellt;
ein anderer Seed kann beispielsweise mit `--seed 2` ausgewählt werden:

```sh
.venv/bin/python -m src.analysis.plot_training_curves regular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs
.venv/bin/python -m src.analysis.plot_training_curves irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs
.venv/bin/python -m src.analysis.plot_training_curves strong_irregular_3s_variable_noise0p3_parameter_budget_20k_train100pct_200epochs
```

Die Befehle verwenden dieselbe Ergebnisgruppe. Die Abbildungen werden je
nach Auswahl unter `figures/toy/results/`, `figures/toy/strong_irregular/results/`
oder `figures/toy/fixed_duration_3s/results/` gespeichert.

Der Distribution-Shift-Versuch verwendet die auf dem irregulären Datensatz
trainierten und validierten AutoNCP- und LSTM-Checkpoints und wertet sie auf dem
vollständigen stark irregulären Datensatz aus:

```sh
.venv/bin/python -m src.analysis.evaluate_distribution_shift
```

Die umgekehrte Richtung verwendet die stark irregulären Trainings- und
Validation-Daten und den vollständigen irregulären Datensatz als externen
Testdatensatz:

```sh
.venv/bin/python -m src.analysis.evaluate_distribution_shift strong-to-irregular
```

### Low-Data-Experiment

Für das Low-Data-Experiment wird nur der Trainingssplit klassenweise auf
25 Prozent reduziert. Validation und Test bleiben unverändert. Maximal 70
Epochen gleichen die geringere Zahl an Batches pro Epoche aus. Early Stopping
beendet einen Lauf, wenn sich der Validation-Macro-F1 zehn Epochen lang nicht
verbessert:

```sh
.venv/bin/python -m src.experiments.toy.run final --dataset data/processed/toy/toy_dataset_regular_3s.npz --results-dir results/toy/archive/train25pct/runs/regular_3s_train25pct_early_stopping --training-data-fraction 0.25 --epochs 70 --early-stopping-patience 10
```

Der zugehörige Vergleichsplot wird so erzeugt:

```sh
.venv/bin/python -m src.analysis.plot_model_comparison regular_3s_train25pct
```

## PyTorch Dataset

```python
from torch.utils.data import DataLoader
from src.data.toy.dataset import ToyHARDataset

dataset = ToyHARDataset("data/processed/toy/toy_dataset.npz")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

batch = next(iter(loader))

signals = batch["signals"]          # (32, 100, 6)
delta_times = batch["delta_times"]  # (32, 100)
labels = batch["label"]             # (32,)
```

## Dataset Inspect

```sh
.venv/bin/python src/data/toy/inspect_data.py
```

Das Skript prüft Sample-Shapes und DataLoader-Batch-Shapes und gibt die
Ergebnisse in der Konsole aus.
