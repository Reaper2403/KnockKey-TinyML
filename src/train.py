#!/usr/bin/env python3
"""Train a tiny sequence-aware softmax classifier without TensorFlow."""

import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .signal_quality import assess_capture, best_pattern_match


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw_legacy"
FLOAT_DIR = ROOT / "models/float"
INT8_DIR = ROOT / "models/int8"
METRICS_DIR = ROOT / "models/metrics"
AUGMENTED_PATH = ROOT / "data/augmented/augmented_features.csv"
LABELS = ["jump", "dash", "shield", "power", "reject"]
LEGACY_TO_CANONICAL = {
    "dash": "jump",      # legacy quick pair became the game jump
    "jump": "dash",      # legacy slow pair became the game dash
    "shield": "shield",
    "power": "power",
    "reject": "reject",
}
SEED = 42
INPUT_SCALE = 1.0 / 64.0


def read_csv(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return rows, rows[0]["label"]


def clean_assessment(rows, label):
    assessment = assess_capture(rows, label)
    if label == "reject":
        good = not any(best_pattern_match(assessment.events_s, target)[0] for target in LABELS[:-1])
    else:
        good = not any(f"not the intended {label} rhythm" in warning for warning in assessment.warnings)
    return good, assessment


def features(assessment):
    event_times, event_scores = assessment.events_s[-5:], assessment.event_scores[-5:]
    event_gaps = [event_times[i + 1] - event_times[i] for i in range(len(event_times) - 1)]
    times = [0.0] * (5 - len(event_times)) + event_times
    scores = [0.0] * (5 - len(event_scores)) + event_scores
    gaps = [0.0] * (4 - len(event_gaps)) + event_gaps
    return np.array([
        len(event_times) / 5.0,
        sum(0.16 <= gap <= 0.55 for gap in event_gaps) / 4.0,
        sum(0.60 <= gap <= 1.40 for gap in event_gaps) / 4.0,
        sum(gap > 1.40 for gap in event_gaps) / 4.0,
        min(max(event_scores, default=0.0), 12.0) / 12.0,
        min(float(np.mean(event_scores)) if event_scores else 0.0, 12.0) / 12.0,
        min(float(np.std(event_scores)) if event_scores else 0.0, 6.0) / 6.0,
        *[item / 3.0 for item in times],
        *[min(item, 12.0) / 12.0 for item in scores],
        *[min(item, 2.0) / 2.0 for item in gaps],
        min(float(np.mean(event_gaps)) if event_gaps else 0.0, 2.0) / 2.0,
        min(float(np.std(event_gaps)) if event_gaps else 0.0, 1.0),
        min(max(event_gaps, default=0.0), 2.0) / 2.0,
    ], dtype=np.float32)


def firmware_features(times, scores):
    """Build features at the same state-aware decision time as the firmware."""
    if not times:
        return features(SimpleNamespace(events_s=[], event_scores=[]))
    delay = 1.25 if len(times) <= 1 else (0.55 if len(times) == 2 else 0.30)
    decision = times[-1] + delay
    window_start = decision - 3.0
    local = [(time - window_start, score) for time, score in zip(times, scores) if time >= window_start][-5:]
    return features(SimpleNamespace(
        events_s=[item[0] for item in local],
        event_scores=[item[1] for item in local],
    ))


def augment_events(times, scores, label, rng, nuisance_probability=0.12):
    """Apply physically meaningful training-only timing and impact variation."""
    if not times:
        return [], []
    local = np.asarray(times[-5:], dtype=np.float32)
    local -= local[0]
    if len(local) > 1:
        gaps = np.diff(local)
        tempo = rng.uniform(0.86, 1.14)
        gaps = gaps * tempo + np.asarray([rng.gauss(0.0, 0.025) for _ in gaps])
        if label == "shield" and len(gaps) >= 2:
            center = float(np.mean(gaps[-2:]))
            gaps[-2:] = np.clip(gaps[-2:], max(0.18, center * 0.72), min(0.58, center * 1.28))
        elif label == "power" and len(gaps) >= 2:
            gaps[-2] = np.clip(gaps[-2], 0.50, 1.42)
            gaps[-1] = np.clip(gaps[-1], 0.16, 0.58)
        else:
            gaps = np.clip(gaps, 0.12, 1.80)
        local = np.concatenate(([0.0], np.cumsum(gaps))).astype(np.float32)
    gain = rng.uniform(0.55, 1.55)
    noisy_scores = [max(0.01, score * gain * rng.uniform(0.78, 1.22) + rng.gauss(0.0, 0.04)) for score in scores[-5:]]

    # Occasional secondary detector peak models table ringing or hand movement.
    if len(local) and rng.random() < nuisance_probability:
        source = rng.randrange(len(local))
        extra_time = float(local[source] + rng.uniform(0.16, 0.34))
        local = np.append(local, extra_time)
        noisy_scores.append(max(0.01, noisy_scores[source] * rng.uniform(0.18, 0.55)))
        ordered = np.argsort(local)[-5:]
        local = local[ordered]
        noisy_scores = [noisy_scores[int(index)] for index in ordered]
    return local.tolist(), noisy_scores


def canonical_training_examples(rng, per_class=500):
    """Cover the valid human timing envelope, not only the recorded medians."""
    generated = []
    for label in LABELS[:-1]:
        for _ in range(per_class):
            if label == "jump":
                gaps = [rng.uniform(0.16, 0.55)]
            elif label == "dash":
                gaps = [rng.uniform(0.60, 1.40)]
            elif label == "shield":
                center = rng.uniform(0.25, 0.52)
                gaps = [
                    min(0.58, max(0.16, center + rng.gauss(0.0, 0.045))),
                    min(0.58, max(0.16, center + rng.gauss(0.0, 0.045))),
                ]
            else:
                gaps = [rng.uniform(0.50, 1.40), rng.uniform(0.16, 0.55)]
            times = [0.0]
            for gap in gaps:
                times.append(times[-1] + gap)
            scores = [10 ** rng.uniform(-0.9, 0.75) for _ in times]
            generated.append((label, firmware_features(times, scores)))
    return generated


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train(x, y):
    rng = np.random.default_rng(SEED)
    classes = len(LABELS)
    weights = rng.normal(0.0, 0.03, size=(x.shape[1], classes)).astype(np.float32)
    bias = np.zeros(classes, dtype=np.float32)
    mw = np.zeros_like(weights); vw = np.zeros_like(weights)
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    targets = np.eye(classes, dtype=np.float32)[y]
    for step in range(1, 3001):
        probabilities = softmax(x @ weights + bias)
        error = (probabilities - targets) / len(x)
        grad_w = x.T @ error + 1e-4 * weights
        grad_b = error.sum(axis=0)
        # Adam keeps the tiny model stable without a deep-learning runtime.
        mw = 0.9 * mw + 0.1 * grad_w; vw = 0.999 * vw + 0.001 * grad_w ** 2
        mb = 0.9 * mb + 0.1 * grad_b; vb = 0.999 * vb + 0.001 * grad_b ** 2
        rate = 0.025 * (0.2 + 0.8 * (1.0 - step / 3500.0))
        weights -= rate * (mw / (1 - 0.9 ** step)) / (np.sqrt(vw / (1 - 0.999 ** step)) + 1e-8)
        bias -= rate * (mb / (1 - 0.9 ** step)) / (np.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)
    return weights, bias


def prediction(x, weights, bias):
    return np.argmax(x @ weights + bias, axis=1)


def main():
    random.seed(SEED); np.random.seed(SEED)
    for directory in (FLOAT_DIR, INT8_DIR, METRICS_DIR, AUGMENTED_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)
    examples, excluded = [], []
    for path in sorted(RAW_DIR.glob("*.csv")):
        rows, legacy_label = read_csv(path)
        if legacy_label not in LEGACY_TO_CANONICAL:
            continue
        label = LEGACY_TO_CANONICAL[legacy_label]
        clean, assessment = clean_assessment(rows, label)
        if clean:
            examples.append((path.name, label, assessment.events_s, assessment.event_scores))
        else:
            excluded.append(path.name)
    y = np.array([LABELS.index(item[1]) for item in examples])
    train_ids, test_ids = [], []
    rng = random.Random(SEED)
    for class_id in range(len(LABELS)):
        ids = np.flatnonzero(y == class_id).tolist()
        rng.shuffle(ids)
        cut = max(1, round(len(ids) * 0.20))
        test_ids.extend(ids[:cut]); train_ids.extend(ids[cut:])
    train_examples = [examples[index] for index in train_ids]
    test_examples = [examples[index] for index in test_ids]
    rng_np = random.Random(SEED)
    augmented_features, augmented_labels, augmented_rows = [], [], []
    for source, label, times, scores in train_examples:
        augmented_features.append(firmware_features(times, scores))
        augmented_labels.append(LABELS.index(label))
        augmented_rows.append((source, 0, label, augmented_features[-1]))
        for variant in range(1, 15):
            aug_times, aug_scores = augment_events(times, scores, label, rng_np)
            augmented_features.append(firmware_features(aug_times, aug_scores))
            augmented_labels.append(LABELS.index(label))
            augmented_rows.append((source, variant, label, augmented_features[-1]))
    for synthetic_index, (label, vector) in enumerate(canonical_training_examples(rng_np)):
        augmented_features.append(vector)
        augmented_labels.append(LABELS.index(label))
        augmented_rows.append(("synthetic_definition", synthetic_index, label, vector))
    x_train = np.stack(augmented_features)
    y_train = np.asarray(augmented_labels)
    x_test = np.stack([firmware_features(times, scores) for _, _, times, scores in test_examples])
    y_test = np.asarray([LABELS.index(label) for _, label, _, _ in test_examples])
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std < 1e-5] = 1.0
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    weights, bias = train(x_train, y_train)
    pred = prediction(x_test, weights, bias)
    cm = [[int(np.sum((y_test == actual) & (pred == guessed))) for guessed in range(len(LABELS))] for actual in range(len(LABELS))]
    # Match the custom Arduino integer inference: int8 input/weights, int32 bias.
    weight_scale = float(np.max(np.abs(weights)) / 127.0) or 1.0
    weights_int8 = np.round(weights / weight_scale).clip(-127, 127).astype(np.int8)
    input_int8 = np.round(x_test / INPUT_SCALE).clip(-128, 127).astype(np.int8)
    bias_int32 = np.round(bias / (INPUT_SCALE * weight_scale)).astype(np.int32)
    quantized_logits = input_int8.astype(np.int32) @ weights_int8.astype(np.int32) + bias_int32
    quantized_pred = np.argmax(quantized_logits, axis=1)
    quantized_cm = [[int(np.sum((y_test == actual) & (quantized_pred == guessed))) for guessed in range(len(LABELS))] for actual in range(len(LABELS))]
    np.savez(
        FLOAT_DIR / "knockkey_float.npz",
        mean=mean,
        std=std,
        weights=weights,
        bias=bias,
        labels=np.asarray(LABELS),
        test_files=np.asarray([item[0] for item in test_examples]),
    )
    np.savez(
        INT8_DIR / "knockkey_int8.npz",
        mean=mean,
        std=std,
        weights_int8=weights_int8,
        weight_scale=weight_scale,
        bias_int32=bias_int32,
        input_scale=INPUT_SCALE,
        labels=np.asarray(LABELS),
        test_files=np.asarray([item[0] for item in test_examples]),
    )
    with AUGMENTED_PATH.open("w", newline="") as handle:
        fieldnames = ["source_file", "variant", "label"] + [f"feature_{index:02d}" for index in range(x_train.shape[1])]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source, variant, label, vector in augmented_rows:
            row = {"source_file": source, "variant": variant, "label": label}
            row.update({f"feature_{index:02d}": f"{float(value):.9g}" for index, value in enumerate(vector)})
            writer.writerow(row)
    metrics = {
        "labels": LABELS,
        "feature_dim": int(x_train.shape[1]),
        "included_examples": {label: int(sum(item[1] == label for item in examples)) for label in LABELS},
        "excluded_recordings": len(excluded),
        "augmented_training_examples": int(len(x_train)),
        "test_examples": {label: int(sum(y_test == index)) for index, label in enumerate(LABELS)},
        "test_accuracy": float(np.mean(pred == y_test)),
        "full_integer_test_accuracy": float(np.mean(quantized_pred == y_test)),
        "confusion_matrix": cm,
        "full_integer_confusion_matrix": quantized_cm,
        "loss": "softmax cross-entropy on ordered event-time, gap, and impact features",
        "decision_rule": "State-aware decision delay using the last 3.0 seconds of event history.",
        "augmentation": "training split only: recorded-clip variation plus canonical full-range timing, impact gain, impact variation, and occasional nuisance peaks",
        "weight_quantization": {"type": "full integer: int8 inputs/weights and int32 bias", "scale": weight_scale},
    }
    metrics["legacy_to_canonical_labels"] = LEGACY_TO_CANONICAL
    metrics["train_files"] = [item[0] for item in train_examples]
    metrics["test_files"] = [item[0] for item in test_examples]
    (METRICS_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
