#!/usr/bin/env python3
"""Replay recent live game taps through INT8 and rule-based recognizers."""

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .benchmark import filtered_rule_predict, int8_predict, rule_predict


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/int8/knockkey_int8.npz"
LOG_GLOB = str(ROOT / "data/gameplay_logs/*.jsonl")
OUT_DIR = ROOT / "models/metrics"


def parse_session(path):
    sequences = []
    taps = []
    for raw in path.open():
        record = json.loads(raw)
        if record.get("event") != "serial":
            continue
        line = record.get("line", "")
        if line.startswith("knock,"):
            match = re.search(r"t_ms=(\d+),score=([0-9.]+)", line)
            if match:
                taps.append((int(match.group(1)) / 1000.0, float(match.group(2))))
        elif line.startswith("result,"):
            if taps:
                first = taps[0][0]
                times = [item[0] - first for item in taps]
                scores = [item[1] for item in taps]
                sequences.append({
                    "session": path.name,
                    "elapsed_s": record["elapsed_s"],
                    "power_meter": record.get("power_meter", 0),
                    "times": times,
                    "scores": scores,
                    "logged_best": re.search(r"best=([^,]+)", line).group(1),
                })
            taps = []
    return sequences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=5)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted((Path(item) for item in glob.glob(LOG_GLOB)), key=lambda item: item.stat().st_mtime, reverse=True)[:args.sessions]
    model = np.load(MODEL_PATH)
    sequences = [sequence for path in paths for sequence in parse_session(path)]
    rows = []
    by_count = defaultdict(Counter)
    for sequence in sequences:
        times, scores = sequence["times"], sequence["scores"]
        model_label = int8_predict(times, scores, model)
        basic_label = rule_predict(times)
        filtered_label = filtered_rule_predict(times, scores)
        gaps = [round((times[index + 1] - times[index]) * 1000) for index in range(len(times) - 1)]
        by_count[len(times)][model_label] += 1
        rows.append({
            "session": sequence["session"],
            "elapsed_s": sequence["elapsed_s"],
            "power_meter": sequence["power_meter"],
            "tap_count": len(times),
            "gaps_ms": "/".join(map(str, gaps)),
            "int8_model": model_label,
            "basic_timing_rule": basic_label,
            "filtered_timing_rule": filtered_label,
            "logged_model": sequence["logged_best"],
        })
    csv_path = OUT_DIR / "gameplay_replay.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    count_oracle_matches = sum(max(labels.values()) for labels in by_count.values())
    summary = {
        "sessions": [path.name for path in paths],
        "live_sequences": total,
        "tap_count_to_model_outputs": {str(count): dict(labels) for count, labels in sorted(by_count.items())},
        "best_possible_one_label_per_count_agreement": count_oracle_matches / total,
        "basic_rule_agreement_with_int8": sum(row["basic_timing_rule"] == row["int8_model"] for row in rows) / total,
        "filtered_rule_agreement_with_int8": sum(row["filtered_timing_rule"] == row["int8_model"] for row in rows) / total,
        "three_tap_sequences": sum(row["tap_count"] == 3 for row in rows),
        "three_tap_model_outputs": dict(Counter(row["int8_model"] for row in rows if row["tap_count"] == 3)),
        "full_meter_power_candidates": [row for row in rows if row["power_meter"] == 100 and row["tap_count"] == 3],
        "runtime": {
            "sample_rate_hz": 100,
            "features": 24,
            "classes": 5,
            "int8_weights": 120,
            "int32_biases": 5,
            "integer_macs_per_inference": 120,
            "measured_inference_us_mean": 214.2,
            "measured_inference_us_median": 204,
            "measured_inference_us_p95": 233,
            "measured_samples": 40,
            "compiled_flash_bytes": 99064,
            "compiled_global_ram_bytes": 46440,
        },
    }
    summary_path = OUT_DIR / "gameplay_replay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(csv_path)
    print(summary_path)


if __name__ == "__main__":
    main()
