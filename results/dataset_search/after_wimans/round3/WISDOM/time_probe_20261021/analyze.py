"""Recompute the bounded WISDOM raw-time probe; no network or training.

Run with the project's Python environment. Requires NumPy.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def analyze(path):
    rows = []
    malformed = 0
    for line in path.read_text().splitlines():
        if not line.startswith("CSI_DATA,"):
            malformed += 1
            continue
        fields = line.split(",")[1:]
        if len(fields) != 25 or not fields[-1].strip().endswith("]"):
            malformed += 1
            continue
        iq = fields[-1].strip()[1:-1].split()
        if len(iq) != 128:
            malformed += 1
            continue
        try:
            # Validate payload integers as in the official parser.
            list(map(int, iq))
            rows.append((int(fields[17]), float(fields[22]),
                         int(fields[23]), int(fields[20])))
        except ValueError:
            malformed += 1
    arr = np.asarray(rows)
    dt = np.diff(arr[:, 0])
    return {
        "file": path.name,
        "scope": "First at most 2000000 bytes only; excludes incomplete first/last lines; not a full recording audit",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "valid_packets": len(rows),
        "malformed_or_incomplete_lines": malformed,
        "local_timestamp_unit": "microsecond per official metadata",
        "duration_s": float((arr[-1, 0] - arr[0, 0]) / 1e6),
        "dt_us": {
            "min": float(dt.min()), "median": float(np.median(dt)),
            "p95": float(np.percentile(dt, 95)),
            "p99": float(np.percentile(dt, 99)), "max": float(dt.max()),
            "mean": float(dt.mean()), "cv": float(dt.std() / dt.mean()),
            "nonpositive": int((dt <= 0).sum()),
            "above_50ms": int((dt > 50_000).sum()),
            "above_100ms": int((dt > 100_000).sum()),
        },
        "declared_csi_len_counts": dict(Counter(str(int(x)) for x in arr[:, 2])),
        "rx_state_counts": dict(Counter(str(int(x)) for x in arr[:, 3])),
        "iq_values_per_accepted_packet": 128,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    reports = [analyze(p) for p in sorted(base.glob("*_prefix.txt"))]
    output = json.dumps(reports, indent=2) + "\n"
    (base / "time_probe.json").write_text(output)
    print(output)
