"""Inspect an NFS-Fi MATLAB v5 domain without changing its packet order.

Usage: .venv/bin/python results/nfs_fi/audit/audit_raw_domain.py RAW.mat OUTPUT.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def audit(path):
    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    samples = np.atleast_1d(data["Data"])
    records = []
    intervals = []
    for index, sample in enumerate(samples):
        time = np.asarray(sample.time).reshape(-1)
        delta = np.diff(time)
        intervals.extend(delta.tolist())
        records.append({
            "sample": index,
            "frames": len(time),
            "valid_flag": int(sample.flag_cond_satisfied),
            "complex_csi": bool(np.iscomplexobj(sample.csi)),
            "shapes_match": (
                np.shape(sample.csi) == (len(time), 234)
                and np.shape(sample.rssi) == (len(time), 3)
            ),
            "finite_time": bool(np.isfinite(time).all()),
            "nonpositive_intervals": int((delta <= 0).sum()),
            "num_point_matches": bool(int(sample.num_point) == len(time)),
            "spanning_error_seconds": float(abs(time[-1] - time[0] - sample.spanning)),
            "cv": float(delta.std() / delta.mean()),
        })
    delta = np.asarray(intervals)
    lengths = np.array([row["frames"] for row in records])
    return {
        "source": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scope": "One complete domain; native order; all samples, without flag filtering",
        "samples": len(records),
        "valid_samples": sum(row["valid_flag"] == 1 for row in records),
        "frames": int(lengths.sum()),
        "frames_min_median_max": [int(lengths.min()), float(np.median(lengths)), int(lengths.max())],
        "intervals": len(delta),
        "interval_median_ms": float(np.median(delta) * 1000),
        "interval_p99_ms": float(np.quantile(delta, .99) * 1000),
        "interval_max_ms": float(delta.max() * 1000),
        "intervals_gt_100ms": int((delta > .1).sum()),
        "intervals_gt_100ms_percent": float((delta > .1).mean() * 100),
        "median_sequence_cv": float(np.median([row["cv"] for row in records])),
        "shape_mismatch_samples": sum(not row["shapes_match"] for row in records),
        "nonpositive_intervals": sum(row["nonpositive_intervals"] for row in records),
        "max_spanning_error_seconds": max(row["spanning_error_seconds"] for row in records),
        "sample_checks": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_mat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.raw_mat)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "sample_checks"}, indent=2))
