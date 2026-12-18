# Toy-Experimente

Dieser Ordner enthält nur die Toy-spezifische Experimentsteuerung:

- `run.py`: Toy-Dataset-Adapter, Toy-Standardpfade, Modellläufe und die einzige
  Kommandozeilenschnittstelle für Toy-Experimente

Beispiele:

```bash
python -m src.experiments.toy.run model cfc
python -m src.experiments.toy.run config --settings configs/toy/parameter_budget/parameter_budget_20k_settings.json
python -m src.experiments.toy.run final
python -m src.experiments.toy.run tune cfc --hidden-size 64 --learning-rate 0.0003
```

Der Trainingslauf liegt ausschließlich in `src/experiments/runner.py`.
Konfigurationsdateien werden gemeinsam durch `src/experiments/config_runner.py`
erkannt und validiert.
