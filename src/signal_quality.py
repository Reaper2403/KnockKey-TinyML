#!/usr/bin/env python3
"""Forgiving, label-aware signal quality checks for one KnockKey capture."""

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import median


PATTERNS = {
    "jump": (2, ((0.18, 0.60),)),
    "dash": (2, ((0.60, 1.40),)),
    "shield": (3, ((0.18, 0.70), (0.18, 0.70))),
    "power": (3, ((0.60, 1.40), (0.18, 0.70))),
}


@dataclass
class Assessment:
    verdict: str
    samples: int
    duration_s: float
    events_s: list[float]
    event_scores: list[float]
    warnings: list[str]
    notes: list[str]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * p)]


def moving_average(values: list[float], n: int = 4) -> list[float]:
    result, total, buffer = [], 0.0, []
    for value in values:
        buffer.append(value)
        total += value
        if len(buffer) > n:
            total -= buffer.pop(0)
        result.append(total / len(buffer))
    return result


def event_stream(rows: list[dict]) -> tuple[list[float], list[float]]:
    acc = [(float(r["ax_g"]) ** 2 + float(r["ay_g"]) ** 2 + float(r["az_g"]) ** 2) ** 0.5 for r in rows]
    gyro = [(float(r["gx_dps"]) ** 2 + float(r["gy_dps"]) ** 2 + float(r["gz_dps"]) ** 2) ** 0.5 for r in rows]
    acc0, gyro0 = median(acc), median(gyro)
    raw = [abs(a - acc0) * 14.0 + max(0.0, g - gyro0) / 12.0 for a, g in zip(acc, gyro)]
    score = moving_average(raw)
    med = median(score)
    mad = median([abs(x - med) for x in score]) or 0.001
    threshold = max(0.12, med + 6.0 * mad, percentile(score, 0.96))
    times = [float(row["t_ms"]) / 1000.0 for row in rows]
    events, last_t = [], -99.0
    for i in range(1, len(score) - 1):
        # Refractory prevents table ringing from becoming several taps.
        if times[i] - last_t < 0.16:
            continue
        if score[i] >= threshold and score[i] >= score[i - 1] and score[i] >= score[i + 1]:
            events.append((times[i], score[i]))
            last_t = times[i]
    return [t for t, _ in events], [s for _, s in events]


def best_pattern_match(events: list[float], label: str) -> tuple[bool, list[float]]:
    expected_count, ranges = PATTERNS[label]
    if len(events) < expected_count:
        return False, []
    best_gaps = []
    best_penalty = float("inf")
    for chosen in combinations(events, expected_count):
        gaps = [chosen[i + 1] - chosen[i] for i in range(expected_count - 1)]
        penalty = sum(
            max(low - gap, 0.0) + max(gap - high, 0.0)
            for gap, (low, high) in zip(gaps, ranges)
        )
        if penalty < best_penalty:
            best_penalty, best_gaps = penalty, gaps
    return best_penalty == 0.0, best_gaps


def assess_capture(rows: list[dict], label: str) -> Assessment:
    warnings, notes = [], []
    if not rows:
        return Assessment("REVIEW", 0, 0.0, [], [], ["no serial samples received"], notes)
    times = [float(row["t_ms"]) / 1000.0 for row in rows]
    duration = times[-1] - times[0]
    if len(rows) < 240 or duration < 2.50:
        warnings.append("capture is short; re-record only if this repeats")
    gaps = [b - a for a, b in zip(times, times[1:])]
    if gaps and percentile(gaps, 0.95) > 0.040:
        warnings.append("some sample timing gaps are large; USB serial may have dropped data")

    events, scores = event_stream(rows)
    if label == "reject":
        if len(events) > 9:
            warnings.append("very busy reject capture; use calmer everyday movement next time")
        else:
            notes.append(f"reject capture has {len(events)} detected impulses")
    elif label in PATTERNS:
        matched, selected_gaps = best_pattern_match(events, label)
        if not matched:
            warnings.append(f"detected {len(events)} tap peaks but not the intended {label} rhythm")
        else:
            notes.append("matched gap(s): " + ", ".join(f"{gap:.2f}s" for gap in selected_gaps))
        if len(events) > 6:
            warnings.append("many peaks detected; keep the hand still after finishing")

    verdict = "PASS" if not warnings else "REVIEW"
    return Assessment(verdict, len(rows), duration, events, scores, warnings, notes)


def format_assessment(result: Assessment) -> str:
    peaks = ", ".join(f"{t:.2f}s" for t in result.events_s) or "none"
    lines = [f"Quality: {result.verdict} | {result.samples} samples / {result.duration_s:.2f}s | peaks: {peaks}"]
    lines.extend(f"  note: {note}" for note in result.notes)
    lines.extend(f"  review: {warning}" for warning in result.warnings)
    return "\n".join(lines)


def format_batch_assessment(results: list[Assessment], label: str) -> str:
    """One calm summary for a batch; individual recordings are never rejected."""
    count = len(results)
    expected_warning = f"not the intended {label} rhythm"
    matched = sum(not any(expected_warning in warning for warning in item.warnings) for item in results)
    quiet = sum(not item.events_s for item in results)
    busy = sum(len(item.events_s) > 6 for item in results)
    median_samples = int(median([item.samples for item in results])) if results else 0
    verdict = "PASS" if count and matched >= 0.70 * count and quiet <= 0.15 * count else "REVIEW"
    lines = [f"Batch quality: {verdict} | {count} saved | expected rhythm found in {matched}/{count}"]
    lines.append(f"median samples: {median_samples}; no detected taps: {quiet}; overly busy: {busy}")
    if verdict == "REVIEW":
        lines.append("Keep the files, but repeat this batch with the on-screen TAP timing before training.")
    return "\n".join(lines)


def read_csv(path: Path) -> tuple[list[dict], str]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return rows, rows[0]["label"] if rows else ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Check one saved KnockKey gesture capture.")
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    rows, label = read_csv(args.file)
    print(f"{args.file.name} ({label})")
    print(format_assessment(assess_capture(rows, label)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
