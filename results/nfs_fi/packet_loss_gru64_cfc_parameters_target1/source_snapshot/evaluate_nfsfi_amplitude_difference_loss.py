"""Paired block-loss evaluation of clean-trained raw-amplitude and difference models."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

import run_nfsfi_validation_comparison as base
from evaluate_nfsfi_packet_loss import keep_indices, retained_deltas

ROOT = base.ROOT
OUT = ROOT / 'results/nfs_fi/packet_loss_amplitude_difference_target1'
RATES = [0, .3, .5, .7]
MASK_SEEDS = [101, 102, 103]
CASES = ['gru_no_time', 'cfc_real', 'cfc_constant']
PLANNED_METRICS = 180
MIN_FREE_GPU_MIB = 3072
GPU_MEMORY_FRACTION = .4
REFERENCE_MASKS = None


def status(stage, **kwargs):
    base.save(OUT / 'status.json', dict(stage=stage, pid=os.getpid(), **kwargs))


def reference(feature, seed, case):
    if feature == 'amplitude':
        return ROOT / 'results/nfs_fi/amplitude_overnight/raw_amplitude_control/target_01' / f'seed_{seed}' / case
    if seed == 10:
        return ROOT / 'results/nfs_fi/amplitude_differences_target1_seed10' / case
    return ROOT / 'results/nfs_fi/amplitude_difference_confirmation_target1' / f'seed_{seed}' / case


def features(amplitude, indices, difference):
    a = amplitude[indices]
    if not difference:
        return a.copy()
    x = np.zeros((len(indices), 118), dtype=np.float32)
    x[:, :117] = np.diff(a.astype(np.float64), axis=0, prepend=a[:1].astype(np.float64))
    return x


def preflight():
    a = np.array([[0, 1], [2, 3], [5, 8], [10, 12]], dtype=np.float32)
    # Two selected channels embedded into the actual 117-dimensional input.
    full = np.zeros((4, 117), dtype=np.float32)
    full[:, :2] = a
    ix = np.array([0, 3])
    diff = features(full, ix, True)
    np.testing.assert_array_equal(diff[0], np.zeros(118))
    np.testing.assert_array_equal(diff[1, :2], [10, 11])
    assert not np.array_equal(diff[1, :2], a[3] - a[2])
    dt = np.array([0, .01, .03, .02], dtype=np.float32)
    np.testing.assert_allclose(retained_deltas(dt, ix), [0, .06])
    for mask_seed in MASK_SEEDS:
        previous = set(range(81))
        for rate in RATES:
            kept = keep_indices(81, 'block', rate, mask_seed, 'preflight')
            assert kept[0] == 0 and kept[-1] == 80 and set(kept) <= previous
            previous = set(kept)
    base.save(OUT / 'preflight.json', dict(
        differences_recomputed_after_deletion=True, first_difference_zero=True,
        real_gaps_accumulated=True, nested_block_masks=True, endpoints_preserved=True))


def aggregate(rows, complete=False):
    grouped = []
    for feature in ['amplitude', 'amplitude_difference']:
        for case in CASES:
            for rate in RATES:
                seeds = []
                for seed in [10, 11, 12]:
                    values = [r for r in rows if (r['feature'], r['case'], r['rate'], r['seed']) ==
                              (feature, case, rate, seed)]
                    if len(values) != (1 if rate == 0 else 3):
                        continue
                    seeds.append(dict(seed=seed, **{
                        m: float(np.mean([r[m] for r in values])) for m in ['accuracy', 'macro_f1']}))
                if seeds:
                    grouped.append(dict(feature=feature, case=case, rate=rate, training_seeds=seeds,
                        **{m: dict(mean=float(np.mean([r[m] for r in seeds])),
                                   seed_sample_std=float(np.std([r[m] for r in seeds], ddof=1)) if len(seeds)>1 else None)
                           for m in ['accuracy', 'macro_f1']}))
    paired = []
    for feature in ['amplitude', 'amplitude_difference']:
        for rate in RATES:
            groups = {r['case']: r for r in grouped if r['feature'] == feature and r['rate'] == rate}
            if 'cfc_real' not in groups or 'cfc_constant' not in groups:
                continue
            real = {r['seed']: r for r in groups['cfc_real']['training_seeds']}
            constant = {r['seed']: r for r in groups['cfc_constant']['training_seeds']}
            common = sorted(real.keys() & constant.keys())
            paired.append(dict(feature=feature, rate=rate, n=len(common), **{
                m: dict(mean=float(np.mean([real[s][m]-constant[s][m] for s in common])),
                        seed_sample_std=float(np.std([real[s][m]-constant[s][m] for s in common], ddof=1)) if len(common)>1 else None)
                for m in ['accuracy', 'macro_f1']}))
    base.save(OUT / 'summary.json', dict(completed_metrics=len(rows), planned_metrics=PLANNED_METRICS,
        complete=complete, results=rows, groups=grouped, cfc_real_minus_constant=paired,
        interpretation='Average loss masks within training seed first, then mean/sample SD across three training seeds; one target only. Frozen clean-trained weights, inference loss only.'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / 'protocol.json').exists():
        raise RuntimeError('Refusing existing evaluation')
    preflight()
    sources = []
    for feature in ['amplitude', 'amplitude_difference']:
        for seed in [10, 11, 12]:
            for case in CASES:
                path = reference(feature, seed, case)
                cfg = json.loads((path / 'config.json').read_text())
                assert cfg['seed'] == seed and cfg['readout'] == 'mean'
                assert cfg['feature_control']['mode'] == feature
                assert cfg['timing_control']['mode'] == ('no_embedding_constant' if case == 'cfc_constant' else 'no_embedding')
                assert not cfg['packet_loss_augmentation']['enabled']
                checkpoint = path / 'best_finetuning.pt'
                sources.append(dict(feature=feature, seed=seed, case=case, path=str(path),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    base.save(OUT / 'protocol.json', dict(target=1, training_seeds=[10,11,12], mask_seeds=MASK_SEEDS,
        features=['amplitude', 'amplitude_difference'], variants=CASES, rates=RATES,
        pattern='Single contiguous block; round(rate*N) removed, first and last retained; nested masks',
        mask_pairing='Identical sample-specific masks for both feature representations, all models and all training seeds',
        differences='Recomputed AFTER deletion between retained original amplitude packets; never gather already differenced packets',
        timing='Real elapsed gaps accumulated across deletion; constant model uses source-training mean for every retained step',
        additional_training=False, selection='Existing minimum target-validation-loss fine-tuning checkpoints, no reselection',
        normalization='Published amplitude scaling retained; no extra sequence zscore; no RSSI/phase/time embedding',
        planned_metrics=PLANNED_METRICS, sources=sources,
        limitations='Exploratory known test, target1 only; synthetic loss, not a measured native loss rate. Both endpoints retained.'))
    started = time.monotonic()
    while True:
        if (OUT / 'STOP_AFTER_CURRENT').exists():
            status('stopped_before_evaluation')
            return
        from queue_nfsfi_gru_cfc_training_parameters import free_gpu_mib
        free = free_gpu_mib()
        if free >= MIN_FREE_GPU_MIB:
            break
        status('waiting_for_gpu_memory', free_mib=free)
        time.sleep(15)
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, device=0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    status('loading_data')
    base.OUT = OUT
    bundle = base.load_bundle()
    splits_path = ROOT / 'results/nfs_fi/overnight_mean_time/target_01/splits.json'
    records = json.loads(splits_path.read_text())['target_test']
    for source in sources:
        cfg = json.loads((Path(source['path'])/'config.json').read_text())
        assert cfg['splits_sha256'] == hashlib.sha256(splits_path.read_bytes()).hexdigest()
    truth = np.array([r['label'] for r in records])
    sample_ids = np.array([r['id'] for r in records])
    indices = [bundle[4][r['id']] for r in records]
    amplitudes = [bundle[0][i, :bundle[2][i], 19:136].copy() for i in indices]
    deltas = [bundle[1][i, :bundle[2][i]].copy() for i in indices]
    del bundle
    total_packets = sum(len(a) for a in amplitudes)
    conditions = [(0, 0)] + [(rate, mask_seed) for rate in RATES[1:] for mask_seed in MASK_SEEDS]
    masks = {}
    for rate, mask_seed in conditions:
        kept = [keep_indices(len(a), 'block', rate, mask_seed, r['id']) for a, r in zip(amplitudes, records)]
        h = hashlib.sha256()
        for r, ix in zip(records, kept):
            h.update(r['id'].encode()); h.update(ix.astype('<i4').tobytes())
        masks[(rate, mask_seed)] = (kept, h.hexdigest())
        if REFERENCE_MASKS is not None:
            with np.load(REFERENCE_MASKS / f'mask_loss{int(rate*100):02d}_m{mask_seed}.npz') as previous:
                np.testing.assert_array_equal(previous['sample_ids'], sample_ids)
                np.testing.assert_array_equal(previous['retained_indices'], np.concatenate(kept).astype(np.int32))
                np.testing.assert_array_equal(previous['retained_offsets'], np.r_[0, np.cumsum([len(ix) for ix in kept])])
        np.savez_compressed(OUT / f'mask_loss{int(rate*100):02d}_m{mask_seed}.npz',
            sample_ids=sample_ids, retained_indices=np.concatenate(kept).astype(np.int32),
            retained_offsets=np.r_[0, np.cumsum([len(ix) for ix in kept])])
    rows = []
    for feature in ['amplitude', 'amplitude_difference']:
        difference = feature == 'amplitude_difference'
        for seed in [10,11,12]:
            for case in CASES:
                path = reference(feature, seed, case)
                cfg = json.loads((path/'config.json').read_text())
                model = base.Model('gru' if case == 'gru_no_time' else 'cfc', readout='mean',
                                   input_size=118 if difference else 117).cuda()
                model.load_state_dict(torch.load(path/'best_finetuning.pt', map_location='cuda')['state'])
                model.eval()
                for rate, mask_seed in conditions:
                    if (OUT/'STOP_AFTER_CURRENT').exists():
                        aggregate(rows); status('stopped_between_conditions', completed_metrics=len(rows)); return
                    kept, mask_hash = masks[(rate, mask_seed)]
                    status('evaluating', feature=feature, seed=seed, case=case,
                           rate=rate, mask_seed=mask_seed, completed_metrics=len(rows))
                    predicted=[]
                    with torch.no_grad():
                        for offset in range(0, len(records), 64):
                            subset = range(offset, min(offset+64, len(records)))
                            lengths = np.array([len(kept[i]) for i in subset], dtype=np.int64)
                            x = np.full((len(lengths), int(lengths.max()), 118 if difference else 117), -1, dtype=np.float32)
                            dt = np.zeros(x.shape[:2], dtype=np.float32)
                            for j,i in enumerate(subset):
                                n = len(kept[i])
                                x[j,:n] = features(amplitudes[i], kept[i], difference)
                                if case == 'cfc_constant':
                                    dt[j,1:n] = cfg['timing_control']['constant_seconds']
                                else:
                                    dt[j,:n] = retained_deltas(deltas[i], kept[i])
                            logits = model(torch.from_numpy(x).cuda(), torch.from_numpy(dt).cuda(), torch.from_numpy(lengths).cuda())
                            assert torch.isfinite(logits).all()
                            predicted.append(logits.argmax(1).cpu().numpy())
                    pred = np.concatenate(predicted)
                    if rate == 0:
                        with np.load(path/'test_predictions.npz') as old:
                            np.testing.assert_array_equal(old['sample_ids'], sample_ids)
                            np.testing.assert_array_equal(old['y_true'], truth)
                            np.testing.assert_array_equal(old['y_pred'], pred)
                    row = dict(feature=feature, seed=seed, case=case, rate=rate, mask_seed=mask_seed,
                        mask_sha256=mask_hash, actual_loss=1-sum(len(ix) for ix in kept)/total_packets,
                        accuracy=float(accuracy_score(truth,pred)),
                        macro_f1=float(f1_score(truth,pred,labels=np.arange(10),average='macro',zero_division=0)))
                    rows.append(row)
                    np.savez_compressed(OUT/f'{feature}_s{seed}_{case}_loss{int(rate*100):02d}_m{mask_seed}.npz',
                                        y_true=truth, y_pred=pred, sample_ids=sample_ids)
                    with (OUT/'metrics.jsonl').open('a') as f:
                        f.write(json.dumps(row)+'\n')
                    aggregate(rows)
                    print(json.dumps(row), flush=True)
                del model
                torch.cuda.empty_cache()
    assert len(rows) == PLANNED_METRICS
    aggregate(rows, complete=True)
    status('completed', completed_metrics=len(rows), elapsed_seconds=time.monotonic()-started)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        import traceback
        status('failed', error=repr(error)); traceback.print_exc(); raise
