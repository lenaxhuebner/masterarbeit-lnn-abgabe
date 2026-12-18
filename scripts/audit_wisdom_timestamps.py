"""Audit actual packet times in all 18 WISDOM training-source recordings.

No intervals are computed across recording or model-window boundaries.
Missing packets are not inferred from gaps without a sender sequence counter.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/dataset_search/after_wimans/round3/WISDOM"
PREPARED = ROOT / "data/processed/wisdom/paper_shape_100x48"
OUTPUT = ROOT / "results/wisdom/timestamp_audit"
sys.path.insert(0, str(SOURCE / "scripts/data_related"))
import preprocess


def stats(values, unit):
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    return {"unit": unit, "count": len(values), "nonfinite": int(len(values) - len(finite)),
            "min": float(np.min(finite)), "mean": float(np.mean(finite)),
            "median": float(np.median(finite)), "p90": float(np.percentile(finite, 90)),
            "p95": float(np.percentile(finite, 95)), "p99": float(np.percentile(finite, 99)),
            "max": float(np.max(finite)), "cv": float(np.std(finite) / np.mean(finite))}


def intervals(delta_us):
    delta_us = np.asarray(delta_us, dtype=np.float64).ravel()
    finite = delta_us[np.isfinite(delta_us)]
    result = stats(delta_us / 1000, "ms")
    result.update(zero=int((finite == 0).sum()), negative=int((finite < 0).sum()),
                  uint32_rollover_candidates=int((finite < -(2 ** 31)).sum()))
    result["gaps"] = {
        f"above_{ms}ms": {"count": int((finite > ms * 1000).sum()),
                           "fraction": float((finite > ms * 1000).mean())}
        for ms in [10, 20, 50, 100, 1000]
    }
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PREPARED / "manifest.json").read_text())
    rows, all_dt, example = [], [], None
    cached = {}
    for split in ["train", "validation", "test"]:
        with np.load(PREPARED / f"{split}_provenance.npz") as p:
            cached[split] = {k: p[k].copy() for k in p.files}
    for f in manifest["files"]:
        path = ROOT / f["path"]
        skipped, errors, frame = preprocess.get_df_from_esp_log(path)
        accepted = frame.loc[~frame.iq_vals.isnull()]
        times = accepted["local_timestamp"].to_numpy(dtype=np.float64)
        dt = np.diff(times)
        assert len(times) == f["valid_iq_rows"]
        all_dt.append(dt)
        used = times[1500:1500 + f["windows"] * 100].reshape(f["windows"], 100)
        for split, p in cached.items():
            mask = p["file_id"] == f["file_id"]
            assert np.array_equal(p["local_timestamp_us"][mask], used[p["window_in_file"][mask]], equal_nan=True)
        s = intervals(dt)
        entry = {"file_id": f["file_id"], "path": f["path"], "label": f["label"],
                 "valid_iq_packets": len(times), "parsed_rows": len(frame),
                 "skipped_fragments_original_parser": skipped, "rows_with_missing_fields": errors,
                 "iq_rows_excluded": int(frame.iq_vals.isnull().sum()),
                 "nonfinite_timestamps": int((~np.isfinite(times)).sum()),
                 "first_local_timestamp_us": float(times[0]), "last_local_timestamp_us": float(times[-1]),
                 "last_minus_first_s": float((times[-1] - times[0]) / 1e6),
                 "rx_state_counts": {str(k): int(v) for k, v in Counter(accepted.rx_state).items()},
                 "intervals": s}
        rows.append(entry)
        if path.name.startswith("lab_walking_") and example is None:
            example = {"file": f["path"], "local_timestamp_us": times[:8].astype(np.int64).tolist(),
                       "delta_ms": (np.diff(times[:8]) / 1000).tolist(),
                       "relative_to_first_ms": ((times[:8] - times[0]) / 1000).tolist()}
        print(path.name, len(times), f"median={s['median']:.3f}ms max={s['max']:.3f}ms", flush=True)
    splits = {}
    model_dt, durations, windows_with_gap = [], [], []
    for split, p in cached.items():
        times = p["local_timestamp_us"]
        delta = np.diff(times, axis=1)
        duration = (times[:, -1] - times[:, 0]) / 1e6
        splits[split] = {"windows": len(times), "within_window_intervals": intervals(delta),
                         "first_to_last_packet_duration": stats(duration, "s"),
                         "windows_with_gap_above_100ms": int((delta > 100000).any(axis=1).sum())}
        model_dt.append(delta.ravel())
        durations.append(duration)
        windows_with_gap.append(np.max(delta, axis=1))
    max_gaps = np.concatenate(windows_with_gap)
    report = {"scope": "All 18 source recordings used in both training runs, not all 26 downloaded files",
              "timestamp_field": "local_timestamp", "unit": "microseconds",
              "clock": "Local packet receive counter, not UTC wall-clock time",
              "metadata_precision_condition": "Modem/light sleep must be disabled; capture setting not verified",
              "alternative_field": "rel_timestamp is host/system time when printing, not the packet receive clock",
              "wrap_or_reset_correction": "None applied; negative intervals reported explicitly",
              "recordings": len(rows), "valid_iq_packets": sum(r["valid_iq_packets"] for r in rows),
              "raw_intervals_no_file_boundaries": intervals(np.concatenate(all_dt)),
              "model_100_packet_windows": {"windows": sum(s["windows"] for s in splits.values()),
                  "within_window_intervals": intervals(np.concatenate(model_dt)),
                  "first_to_last_packet_duration": stats(np.concatenate(durations), "s"),
                  "windows_with_gaps": {f"above_{ms}ms": {"count": int((max_gaps > ms * 1000).sum()),
                      "fraction": float((max_gaps > ms * 1000).mean())} for ms in [50, 100, 1000]}},
              "splits": splits, "files": rows, "example": example,
              "packet_loss": {"loss_rate_identifiable": False,
                  "received_rows_nonzero_rx_state": sum(v for r in rows for k, v in r["rx_state_counts"].items() if k != "0"),
                  "skipped_fragments_original_parser": sum(r["skipped_fragments_original_parser"] for r in rows),
                  "reason": "No per-packet sender sequence number, sent-packet count or verified fixed transmit schedule in the logged schema. Receive gaps alone do not identify lost transmissions.",
                  "rx_state_note": "Only received/logged packets have an rx_state; zero errors do not demonstrate zero loss",
                  "logging_note": "Skipped/malformed fragments and deliberately trimmed boundary packets are distinct from radio packet loss"},
              "checks": {"cached_window_times_exactly_match_raw_parser_all_files": True,
                         "no_intervals_across_files_or_windows": True}}
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUTPUT / "per_recording.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["file", "label", "packets", "duration_s", "median_dt_ms", "p99_dt_ms", "max_dt_ms", "cv", "nonpositive_dt", "gaps_above_100ms"])
        for r in rows:
            s = r["intervals"]
            w.writerow([r["path"], r["label"], r["valid_iq_packets"], r["last_minus_first_s"],
                        s["median"], s["p99"], s["max"], s["cv"], s["zero"] + s["negative"],
                        s["gaps"]["above_100ms"]["count"]])
    print(json.dumps({k: report[k] for k in ["recordings", "valid_iq_packets", "raw_intervals_no_file_boundaries", "model_100_packet_windows", "example"]}, indent=2))


if __name__ == "__main__":
    main()
