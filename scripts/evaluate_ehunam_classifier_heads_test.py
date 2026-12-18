"""Evaluate the four full-summary classifier heads on test person F."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.evaluate_ehunam_aggregation_test as evaluation


if __name__ == '__main__':
    base = evaluation.BASE
    previous = evaluation.OUTPUT
    output = ROOT / 'results/ehunam/classifier_heads_posthoc_test_f'
    output.mkdir(parents=True, exist_ok=True)
    for name, old_name in [('linear', 'full_summary_linear'), ('mlp32', 'full_summary_mlp32')]:
        for seed in (1, 2, 3):
            source = previous / f'{old_name}_seed{seed}.json'
            record = json.loads(source.read_text())
            record.update(variant=name, reused_from=str(source))
            (output / f'{name}_seed{seed}.json').write_text(json.dumps(record, indent=2)+'\n')
    evaluation.OUTPUT = output
    evaluation.VARIANTS = {
        'linear': base / '02_classifier_size/hidden_linear',
        'mlp16': base / '02_classifier_size/hidden_16',
        'mlp32': base / '01_aggregation/full_summary_mlp32',
        'mlp64': base / '02_classifier_size/hidden_64',
    }
    evaluation.main()
