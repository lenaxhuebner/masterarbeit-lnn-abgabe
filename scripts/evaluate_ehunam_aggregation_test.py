"""Evaluate archived validation-selected aggregation checkpoints on test F."""
from pathlib import Path
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from src.analysis.evaluate_ehunam_test_confusions import evaluate_test_summary

BASE = ROOT / 'results/ehunam/runs/weekend_lstm_aggregation_search'
OUTPUT = ROOT / 'results/ehunam/aggregation_posthoc_test_f'
VARIANTS = {
    'last_linear': BASE / '01_aggregation/last_linear',
    'last_mlp32': BASE / '01_aggregation/last_mlp32',
    'attention_mlp32': BASE / '01_aggregation/attention_mlp32',
    'last_attention_mlp32': BASE / '01_aggregation/last_attention_mlp32',
    'full_summary_mlp32': BASE / '01_aggregation/full_summary_mlp32',
    'full_summary_linear': BASE / '02_classifier_size/hidden_linear',
}


def main():
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {'protocol': 'posthoc evaluation of unchanged minimum-validation-loss checkpoints',
              'test_subject': 'f', 'selection_uses_test': False, 'variants': {}}
    for variant, folder in VARIANTS.items():
        runs = []
        paths = sorted(folder.glob('lstm_seed[123]_*_summary.json'))
        assert len(paths) == 3, (variant, paths)
        for path in paths:
            summary = json.loads(path.read_text())
            output = OUTPUT / f'{variant}_seed{summary["seed"]}.json'
            digest = hashlib.sha256(Path(summary['checkpoint_path']).read_bytes()).hexdigest()
            if output.exists():
                record = json.loads(output.read_text())
                assert record['checkpoint_sha256'] == digest
            else:
                start = time.perf_counter()
                result, matrix, classes = evaluate_test_summary(path, device, batch_size=8)
                assert result['test_subject'] == 'f' and result['samples'] == 2854
                record = dict(result, variant=variant, checkpoint_sha256=digest,
                    validation_macro_f1=summary['best_val_f1_macro'],
                    best_epoch=summary['best_epoch'], classes=classes,
                    confusion_matrix=matrix.tolist(), elapsed_seconds=time.perf_counter()-start)
                output.write_text(json.dumps(record, indent=2)+'\n')
            runs.append(record)
            print(variant, 'seed', record['seed'], 'test Macro-F1', record['macro_f1'],
                  'accuracy', record['accuracy'], flush=True)
        report['variants'][variant] = {
            'test_macro_f1_mean': float(np.mean([r['macro_f1'] for r in runs])),
            'test_macro_f1_std': float(np.std([r['macro_f1'] for r in runs], ddof=1)),
            'test_accuracy_mean': float(np.mean([r['accuracy'] for r in runs])),
            'validation_macro_f1_mean': float(np.mean([r['validation_macro_f1'] for r in runs])),
            'seeds': [r['seed'] for r in runs]}
        (OUTPUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['variants'],indent=2),flush=True)


if __name__ == '__main__':
    main()
