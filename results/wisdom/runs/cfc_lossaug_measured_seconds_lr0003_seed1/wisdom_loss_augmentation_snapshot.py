"""Deterministic paired packet-removal streams, without padding."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evaluate_wisdom_overnight_loss import retained_indices
from wisdom_overnight_common import DATA, ROOT, RUNS

OUT = ROOT / "results/wisdom/loss_augmented_training"
RATES = [0.0, .1, .3, .5, .7]
VALIDATION_MASK_SEED = 202


def folder(mode, seed):
    return f"cfc_lossaug_{mode}_seconds_lr0003_seed{seed}"


def load_data():
    result = {}
    for split in ["train", "validation"]:
        x = np.load(DATA / f"{split}_x.npy").astype(np.float32, copy=False)
        y = np.load(DATA / f"{split}_y.npy").astype(np.float32, copy=False)
        t = np.load(DATA / f"{split}_provenance.npz")["local_timestamp_us"]
        assert x.shape[1:] == (50, 50) and t.shape == x.shape[:2] and y.shape == (len(x), 6)
        assert np.isfinite(x).all() and np.isfinite(t).all() and (np.diff(t, axis=1) > 0).all()
        result[split] = (x, y, t)
    return result


def prepare_batch(data, window_ids, packet_ids, mode, training_mean):
    x, y, times = data
    amplitudes = x[np.asarray(window_ids)[:, None], packet_ids]
    stamps = times[np.asarray(window_ids)[:, None], packet_ids]
    delta = np.zeros(stamps.shape, np.float64)
    delta[:, 1:] = np.diff(stamps, axis=1) / 1e6
    assert (delta[:, 1:] > 0).all()
    if mode == "constant":
        delta[:, 1:] = training_mean
    elif mode != "measured":
        raise ValueError(mode)
    return {"amplitudes": amplitudes, "delta_seconds": delta.astype(np.float32)[..., None]}, y[window_ids]


def epoch_plan(seed, epoch, windows):
    """Same order, rates and masks for both time policies within a seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 72139]))
    order = rng.permutation(windows)
    batches = math.ceil(windows / 8)
    rate_ids = np.resize(np.arange(len(RATES)), batches)
    rng.shuffle(rate_ids)
    for batch in range(batches):
        ids = order[batch * 8:(batch + 1) * 8]
        rate_id = int(rate_ids[batch])
        pattern = "iid" if int(rng.integers(0, 2)) == 0 else "block"
        mask_seed = int(rng.integers(0, 2**32))
        packet_ids = retained_indices(len(ids), 50, RATES[rate_id], pattern, mask_seed)
        yield ids, packet_ids, rate_id, pattern


def training_stream(data, mode, seed, training_mean, digest_path=None):
    epoch = 0
    while True:
        order_hash, mask_hash = hashlib.sha256(), hashlib.sha256()
        counts = {str(rate): 0 for rate in RATES}
        for batch, (ids, packet_ids, rate_id, pattern) in enumerate(epoch_plan(seed, epoch, len(data[0]))):
            order_hash.update(ids.astype("<i8").tobytes())
            mask_hash.update(packet_ids.shape[1].to_bytes(2, "little"))
            mask_hash.update(packet_ids.astype("u1").tobytes())
            counts[str(RATES[rate_id])] += len(ids)
            if batch + 1 == math.ceil(len(data[0]) / 8) and digest_path:
                record = dict(epoch=epoch + 1, windows=len(data[0]), order_sha256=order_hash.hexdigest(),
                    retained_masks_sha256=mask_hash.hexdigest(), windows_by_loss_rate=counts)
                with Path(digest_path).open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            yield prepare_batch(data, ids, packet_ids, mode, training_mean)
        epoch += 1


def validation_plan(windows):
    """Fixed mixture independent of training seed and evaluation-mask seeds."""
    rng = np.random.default_rng(VALIDATION_MASK_SEED)
    rate_ids = np.resize(np.arange(len(RATES)), windows)
    rng.shuffle(rate_ids)
    groups = []
    for rate_id, rate in enumerate(RATES):
        ids = np.flatnonzero(rate_ids == rate_id)
        packet_ids = []
        for _ in ids:
            pattern = "iid" if int(rng.integers(0, 2)) == 0 else "block"
            packet_ids.append(retained_indices(1, 50, rate, pattern, int(rng.integers(0, 2**32)))[0])
        groups.append((ids, np.asarray(packet_ids, np.int64)))
    return groups


def validation_stream(data, mode, training_mean, groups):
    for ids, packets in groups:
        for start in range(0, len(ids), 8):
            yield prepare_batch(data, ids[start:start + 8], packets[start:start + 8], mode, training_mean)


def dataset(generator):
    import tensorflow as tf
    signature = ({"amplitudes": tf.TensorSpec((None, None, 50), tf.float32),
                  "delta_seconds": tf.TensorSpec((None, None, 1), tf.float32)}, tf.TensorSpec((None, 6), tf.float32))
    result = tf.data.Dataset.from_generator(generator, output_signature=signature)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 2
    options.experimental_deterministic = True
    return result.with_options(options).prefetch(1)
