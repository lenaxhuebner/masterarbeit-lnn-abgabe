"""Create reviewable TF1-compat copies; never modify downloaded original sources."""
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'results/dataset_search/after_wimans/model_independent/DeepSeg'
OUT = ROOT / 'results/deepseg/compat'


def main():
    changes = []
    for folder in ['04Segment_StateInference', '06Classification_ClassifyActivity']:
        destination = OUT / folder
        destination.mkdir(parents=True, exist_ok=True)
        for path in sorted((SRC / folder).glob('*.py')):
            original = path.read_text()
            text = original.replace('import tensorflow as tf',
                                    'import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()')
            text = text.replace('from tensorflow.contrib.framework.python.ops import add_arg_scope',
                                'from tf_slim import add_arg_scope')
            # Tensor truth-value conversion was removed; None check is identical
            # to the original intent of selecting EMA variables if present.
            text = text.replace('return ema_var if ema_var else var',
                                'return ema_var if ema_var is not None else var')
            if path.name.startswith('1train_'):
                text = text.replace('args = parser.parse_args()', '''parser.add_argument('--epochs', type=int, default=1600)
parser.add_argument('--output', default='./saveModel')
parser.add_argument('--classes', type=int, default=10)
args = parser.parse_args()''')
                text = text.replace("flags.DEFINE_integer('epoch', 1600,", "flags.DEFINE_integer('epoch', args.epochs,")
                text = text.replace("flags.DEFINE_integer('category_number', 10,", "flags.DEFINE_integer('category_number', args.classes,")
                text = text.replace("flags.DEFINE_string('saveDir', './saveModel',", "flags.DEFINE_string('saveDir', args.output,")
                text = text.replace('tf.app.run()', 'tf.app.run(argv=[sys.argv[0]])')
                # GPU allocator and bounded CPU thread pools only, no model change.
                text = text.replace('with sv.managed_session() as sess:',
                    "with sv.managed_session(config=tf.ConfigProto(allow_soft_placement=False, "
                    "intra_op_parallelism_threads=4, inter_op_parallelism_threads=2, "
                    "gpu_options=tf.GPUOptions(allow_growth=True))) as sess:")
                # Preserve original text metrics and additionally append full precision.
                marker = '                print("Ep%d %ds lossLab='
                position = text.index(marker)
                extra = '''                import json
                from pathlib import Path
                metrics_row = dict(epoch=int(epoch), seconds=float(time.time()-begin),
                    train_loss=float(train_loss_lab), train_accuracy=float(train_acc),
                    test_accuracy=float(test_acc), test_accuracy_ema=float(test_acc_ema),
                    test_f1_batch_mean_ema=float(f1All_ema),
                    best_test_accuracy=float(accMax[0]),
                    best_test_accuracy_ema=float(accMax_ema[0]))
                metrics_path = Path(FLAGS.saveDir).parent / 'metrics.jsonl'
                with metrics_path.open('a') as metrics_file:
                    metrics_file.write(json.dumps(metrics_row) + '\\n')
                status = dict(stage='training', completed_epochs=int(epoch)+1,
                    total_epochs=int(FLAGS.epoch), last_metrics=metrics_row)
                status_path = Path(FLAGS.saveDir).parent / 'status.json'
                status_tmp = status_path.with_suffix('.json.tmp')
                status_tmp.write_text(json.dumps(status, indent=2))
                status_tmp.replace(status_path)
'''
                text = text[:position] + extra + text[position:]
            (destination / path.name).write_text(text)
            changes.append({'source': str(path.relative_to(ROOT)),
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'copy': str((destination / path.name).relative_to(ROOT))})
            (destination / (path.name + '.patch')).write_text(''.join(difflib.unified_diff(
                original.splitlines(True), text.splitlines(True),
                fromfile='original/' + path.name, tofile='compat/' + path.name)))
    (OUT / 'sources.json').write_text(json.dumps(changes, indent=2))
    print('Created compatible copies and diffs:', OUT)


if __name__ == '__main__':
    main()
