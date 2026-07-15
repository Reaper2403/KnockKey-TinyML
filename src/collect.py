#!/usr/bin/env python3
"""Collect one labelled KnockKey game pattern per CSV file from the Arduino."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import random
import sys
import time

try:
    import serial
except ImportError:
    print("pyserial is required. Install it with: python3 -m pip install pyserial", file=sys.stderr)
    raise

from .signal_quality import assess_capture, format_batch_assessment


LABELS = {
    "1": {
        "label": "jump",
        "gaps": ((0.25, 0.45),),
    },
    "2": {
        "label": "dash",
        "gaps": ((0.75, 1.15),),
    },
    "3": {
        "label": "shield",
        "gaps": ((0.30, 0.50), (0.30, 0.50)),
    },
    "4": {
        "label": "power",
        "gaps": ((0.75, 1.15), (0.25, 0.45)),
    },
    "5": {
        "label": "reject",
        "gaps": (),
    },
}
COLUMNS = [
    "capture_id", "label_key", "label", "sample_index", "t_ms",
    "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps",
]


def open_serial(port: str, baud: int) -> serial.Serial:
    # A short timeout keeps terminal tap cues accurate while raw samples arrive.
    ser = serial.Serial(port, baudrate=baud, timeout=0.02)
    time.sleep(2.0)  # Nano resets when the serial port opens.
    ser.reset_input_buffer()
    return ser


def wait_for(ser: serial.Serial, prefix: str, timeout_s: float = 8.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith(prefix):
            return line
    raise TimeoutError(f"Board did not send {prefix!r}.")


def cue_schedule(guide: dict) -> list[float]:
    return [random.uniform(low, high) for low, high in guide["gaps"]]


def show_tap_cue(label: str, take: tuple[int, int] | None, gap_s: float | None) -> None:
    if take:
        print(f"\n{label.upper()} {take[0]}/{take[1]}")
    if label == "reject":
        print("MAKE ANY WRONG RHYTHM")
        return
    print("TAP")
    if gap_s is not None:
        print(f"wait {gap_s:.2f}s")


def record_capture(
    ser: serial.Serial,
    output_dir: Path,
    key: str,
    take: tuple[int, int] | None = None,
):
    guide = LABELS[key]
    label = guide["label"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    output_file = output_dir / f"{stamp}_{key}_{label}.csv"
    ser.write(f"{key}\n".encode("ascii"))
    ser.flush()
    wait_for(ser, "# START")

    rows = []
    scheduled_gaps = cue_schedule(guide)
    tap_times: list[float] = []
    next_tap = 0
    while True:
        now = time.monotonic()
        while next_tap < len(tap_times) and now >= tap_times[next_tap]:
            next_gap = scheduled_gaps[next_tap] if next_tap < len(scheduled_gaps) else None
            show_tap_cue(label, take if next_tap == 0 else None, next_gap)
            next_tap += 1
        raw = ser.readline().decode("utf-8", errors="replace").strip()
        if not raw:
            continue
        if raw.startswith("# END"):
            break
        if raw.startswith("# TAP_NOW"):
            start = time.monotonic()
            tap_times = [start]
            for gap in scheduled_gaps:
                tap_times.append(tap_times[-1] + gap)
            continue
        if raw.startswith("#"):
            continue
        parts = raw.split(",")
        if len(parts) == len(COLUMNS):
            rows.append(dict(zip(COLUMNS, parts)))
        else:
            print(f"Skipping malformed serial row: {raw}", file=sys.stderr)

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    assessment = assess_capture(rows, label)
    return output_file, assessment


def parse_request(request: str) -> tuple[str, int] | None:
    """Accept a single key (3) or a no-pause batch request (3x20)."""
    if "x" not in request:
        return (request, 1) if request in LABELS else None
    key, count = request.split("x", 1)
    if key not in LABELS:
        return None
    try:
        repetitions = int(count)
    except ValueError:
        return None
    return (key, repetitions) if 1 <= repetitions <= 100 else None


def record_batch(ser: serial.Serial, output_dir: Path, key: str, repetitions: int) -> None:
    guide = LABELS[key]
    print(f"\nGuided batch: {guide['label'].upper()} x {repetitions}")
    assessments = []
    for index in range(1, repetitions + 1):
        _, assessment = record_capture(ser, output_dir, key, (index, repetitions))
        assessments.append(assessment)
    print("\n" + format_batch_assessment(assessments, guide["label"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect labelled KnockKey game-pattern IMU captures.")
    parser.add_argument("--port", default="/dev/cu.usbmodem1201")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--output-dir", default="data/new_captures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Opening {args.port} at {args.baud} baud. Close Arduino Serial Monitor first.")
    with open_serial(args.port, args.baud) as ser:
        print("Keys: 1=jump  2=dash  3=shield  4=power  5=reject  q=quit")
        print("Use a batch such as 2x20. Tap only when the word TAP appears.")
        while True:
            request = input("\nPattern [1/2/3/4/5 or 1x20/q]: ").strip().lower()
            if request == "q":
                ser.write(b"s\n")
                return 0
            parsed = parse_request(request)
            if parsed is None:
                print("Use 1, 2, 3, 4, 5, a batch such as 1x20, or q.")
                continue
            key, repetitions = parsed
            try:
                record_batch(ser, output_dir, key, repetitions)
            except KeyboardInterrupt:
                ser.write(b"s\n")
                raise


if __name__ == "__main__":
    raise SystemExit(main())
