#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "clean_full_integer_accuracy": 1.0,
    "noisy_int8_accuracy": 0.8833333333333333,
    "noisy_filtered_rule_accuracy": 0.8444444444444444,
    "noisy_count_only_oracle_accuracy": 0.5287037037037037,
    "shield_power_int8_accuracy": 0.9380952380952381,
}


def main():
    training = json.loads((ROOT / "models/metrics/training_metrics.json").read_text())
    stream = json.loads((ROOT / "models/metrics/stream_benchmark.json").read_text())
    actual = {
        "clean_full_integer_accuracy": training["full_integer_test_accuracy"],
        "noisy_int8_accuracy": stream["noisy_joined_stream"]["int8_model_accuracy"],
        "noisy_filtered_rule_accuracy": stream["noisy_joined_stream"]["filtered_rule_accuracy"],
        "noisy_count_only_oracle_accuracy": stream["noisy_joined_stream"]["count_only_oracle_accuracy"],
        "shield_power_int8_accuracy": stream["noisy_joined_stream"]["shield_power_model_accuracy"],
    }
    failures = [name for name, expected in EXPECTED.items() if abs(actual[name] - expected) > 1e-12]
    if failures:
        raise SystemExit("Metric mismatch: " + ", ".join(failures))
    print("Verified deterministic metrics:")
    for name, value in actual.items():
        print(f"  {name}={value:.6f}")


if __name__ == "__main__":
    main()
