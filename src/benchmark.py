#!/usr/bin/env python3
"""Deployment-faithful TinyML versus timing rules on noisy joined streams."""

import csv
import json
import random
from pathlib import Path

import numpy as np

from .signal_quality import assess_capture, best_pattern_match
from .train import LABELS, LEGACY_TO_CANONICAL, INPUT_SCALE, augment_events, firmware_features


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw_legacy"
MODEL_PATH = ROOT / "models/int8/knockkey_int8.npz"
RESULT_PATH = ROOT / "models/metrics/stream_benchmark.json"
SEED = 20260715


def read_csv(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return rows, rows[0]["label"]


def clean(rows, label):
    result = assess_capture(rows, label)
    if label == "reject":
        usable = not any(best_pattern_match(result.events_s, name)[0] for name in LABELS[:-1])
    else:
        usable = not any(f"not the intended {label} rhythm" in warning for warning in result.warnings)
    return usable, result


def rule_predict(times):
    """Deliberately basic count-plus-fixed-gap signal-processing baseline."""
    gaps = np.diff(times) if len(times) > 1 else []
    if len(times) == 2:
        if 0.16 <= gaps[0] <= 0.55:
            return "jump"
        if 0.60 <= gaps[0] <= 1.40:
            return "dash"
    if len(times) == 3:
        quick = [0.16 <= gap <= 0.58 for gap in gaps]
        if quick == [True, True] and abs(gaps[0] - gaps[1]) <= 0.22:
            return "shield"
        if 0.60 <= gaps[0] <= 1.40 and quick[1]:
            return "power"
    return "reject"


def filtered_rule_predict(times, scores):
    """A stronger DSP baseline that rejects weak peaks before timing rules."""
    if not times:
        return "reject"
    maximum = max(scores)
    kept = [(time, score) for time, score in zip(times, scores) if score >= max(0.10, 0.22 * maximum)]
    if len(kept) > 3:
        kept = sorted(sorted(kept, key=lambda item: item[1])[-3:])
    return rule_predict([item[0] for item in kept])


def int8_predict(times, scores, model):
    vector = (firmware_features(times, scores) - model["mean"]) / model["std"]
    inputs = np.round(vector / INPUT_SCALE).clip(-128, 127).astype(np.int8)
    logits = inputs.astype(np.int32) @ model["weights_int8"].astype(np.int32) + model["bias_int32"].astype(np.int32)
    return LABELS[int(np.argmax(logits))]


def noisy_variant(times, scores, label, rng):
    """Harsher than training: rhythm/force variation plus detector artifacts."""
    noisy_times, noisy_scores = augment_events(times, scores, label, rng, nuisance_probability=0.24)
    if not noisy_times:
        return noisy_times, noisy_scores
    # A weak extra impact may appear near an action in continuous table play.
    if rng.random() < 0.10:
        extra = max(0.0, noisy_times[0] - rng.uniform(0.18, 0.42))
        noisy_times.append(extra)
        noisy_scores.append(max(0.01, np.median(noisy_scores) * rng.uniform(0.10, 0.35)))
        order = np.argsort(noisy_times)[-5:]
        noisy_times = [noisy_times[int(index)] for index in order]
        noisy_scores = [noisy_scores[int(index)] for index in order]
    # Rare missed detector peak is retained as a hard, realistic failure case.
    if len(noisy_times) > 1 and rng.random() < 0.035:
        missed = rng.randrange(len(noisy_times))
        noisy_times.pop(missed)
        noisy_scores.pop(missed)
    return noisy_times, noisy_scores


def accuracy(actual, predicted):
    return float(np.mean(np.asarray(actual) == np.asarray(predicted)))


def confusion(actual, predicted):
    return [[sum(a == row and p == col for a, p in zip(actual, predicted)) for col in LABELS] for row in LABELS]


def per_class(actual, predicted):
    return {
        label: accuracy([a for a in actual if a == label], [p for a, p in zip(actual, predicted) if a == label])
        for label in LABELS
    }


def evaluate(examples, model, noisy, repeats=1):
    rng = random.Random(SEED + (100 if noisy else 0))
    actual, model_predictions, rule_predictions, filtered_rule_predictions = [], [], [], []
    elapsed = 0.0
    observed_counts = []
    for _ in range(repeats):
        ordered = examples[:]
        rng.shuffle(ordered)
        for label, times, scores, _ in ordered:
            if noisy:
                times, scores = noisy_variant(times, scores, label, rng)
            else:
                times, scores = list(times), list(scores)
            # Join actions into a continuous timeline with realistic post-decision gaps.
            duration = times[-1] if times else 0.0
            delay = 1.25 if len(times) <= 1 else (0.55 if len(times) == 2 else 0.30)
            elapsed += duration + delay + rng.uniform(0.15, 0.85)
            actual.append(label)
            observed_counts.append(len(times))
            model_predictions.append(int8_predict(times, scores, model))
            rule_predictions.append(rule_predict(times))
            filtered_rule_predictions.append(filtered_rule_predict(times, scores))
    count_groups = {}
    for count in set(observed_counts):
        labels_at_count = [label for label, observed in zip(actual, observed_counts) if observed == count]
        count_groups[count] = max(labels_at_count.count(label) for label in LABELS)
    return {
        "stream_actions": len(actual),
        "stream_duration_s": round(elapsed, 1),
        "int8_model_accuracy": accuracy(actual, model_predictions),
        "rule_accuracy": accuracy(actual, rule_predictions),
        "filtered_rule_accuracy": accuracy(actual, filtered_rule_predictions),
        "count_only_oracle_accuracy": sum(count_groups.values()) / len(actual),
        "int8_model_per_class": per_class(actual, model_predictions),
        "rule_per_class": per_class(actual, rule_predictions),
        "filtered_rule_per_class": per_class(actual, filtered_rule_predictions),
        "int8_model_confusion": confusion(actual, model_predictions),
        "rule_confusion": confusion(actual, rule_predictions),
        "filtered_rule_confusion": confusion(actual, filtered_rule_predictions),
        "shield_power_model_accuracy": accuracy(
            [a for a in actual if a in ("shield", "power")],
            [p for a, p in zip(actual, model_predictions) if a in ("shield", "power")],
        ),
        "shield_power_rule_accuracy": accuracy(
            [a for a in actual if a in ("shield", "power")],
            [p for a, p in zip(actual, rule_predictions) if a in ("shield", "power")],
        ),
        "shield_power_filtered_rule_accuracy": accuracy(
            [a for a in actual if a in ("shield", "power")],
            [p for a, p in zip(actual, filtered_rule_predictions) if a in ("shield", "power")],
        ),
    }


def main():
    model = np.load(MODEL_PATH)
    held_out = set(model["test_files"].tolist())
    examples = []
    for path in sorted(RAW_DIR.glob("*.csv")):
        if path.name not in held_out:
            continue
        rows, legacy_label = read_csv(path)
        label = LEGACY_TO_CANONICAL[legacy_label]
        usable, result = clean(rows, label)
        if usable:
            examples.append((label, result.events_s, result.event_scores, path.name))
    clean_result = evaluate(examples, model, noisy=False)
    noisy_result = evaluate(examples, model, noisy=True, repeats=20)
    report = {
        "labels": LABELS,
        "held_out_real_clips": len(examples),
        "baseline": "basic fixed-gap rules plus a stronger score-filtered fixed-gap variant; no learned parameters",
        "model": "24-feature softmax classifier using exact Arduino full-integer inference",
        "clean_held_out": clean_result,
        "noisy_joined_stream": noisy_result,
        "noise": "tempo and gap jitter, amplitude/gain changes, nuisance peaks, weak background impacts, and 3.5% missed peaks",
    }
    RESULT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
