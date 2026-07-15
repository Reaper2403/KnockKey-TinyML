



# KnockKey TinyML Game Controller

KnockKey is an edge-ML temporal gesture controller for an Arduino Nano 33 BLE
Sense. Finger taps on a table become jump, dash, shield and power actions in a
desktop platform game. The project began as a knock-count unlocker, then moved
to same-count temporal gestures because counting alone does not justify ML.



https://github.com/user-attachments/assets/8f300253-1e30-4d5f-b14c-dffcf85ac5b1



## Why TinyML?

Tap count cannot distinguish the command pairs:

- `jump`: two quick taps
- `dash`: two slow taps
- `shield`: three approximately equal taps
- `power`: three taps with a long-then-short rhythm

On a labeled 1,080-action noisy joined stream, an intentionally generous
count-only oracle reaches 52.9%, basic timing rules reach 66.9%, score-filtered
rules reach 84.4%, and the exact deployed INT8 model reaches **88.3%**. Clean
held-out clips are 100% for both rules and ML; the learned advantage appears
under timing, force and detector variation.

## Repository layout

```text
data/raw_legacy/       423 unchanged IMU captures
data/augmented/        deterministic training-only feature augmentation
data/gameplay_logs/    five live sessions for qualitative replay
src/                   collection, training, export, benchmark and replay code
models/float/          full-precision trained model
models/int8/           full-integer deployment artifact
models/metrics/        generated metrics and replay tables
firmware/collector/    Arduino data-collection firmware
firmware/runtime/      Arduino inference firmware and generated model header
game/                  logged Tkinter platform game
tests/                 data, label and artifact checks
```

## Reproduce all results

Python 3.11 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make reproduce
```

The command retrains both model forms, rewrites augmented data, exports the
Arduino header, reruns the noisy-stream benchmark, replays the included game
logs, runs tests and verifies the expected metrics. All randomness is seeded.

## Key results

| Evaluation | Count only | Basic rules | Filtered rules | INT8 model |
|---|---:|---:|---:|---:|
| Clean held-out clips | 63.0% | 100% | 100% | **100%** |
| Noisy joined stream | 52.9% | 66.9% | 84.4% | **88.3%** |
| Shield and power subset | n/a | 61.4% | 91.7% | **93.8%** |

See `models/metrics/stream_benchmark.json` for confusion matrices and per-class
recall. Gameplay replay is deliberately reported as agreement, not accuracy,
because those sessions do not contain ground-truth intent.

## Edge deployment

- Arduino Nano 33 BLE Sense, nRF52840
- 100 Hz accelerometer and gyroscope sampling
- 24 temporal and impact features
- Five classes
- 120 INT8 weights and five INT32 biases
- 120 integer MACs per inference
- 204 microseconds median, 233 microseconds p95 on-board inference (`n=40`)
- 300 ms post-pattern decision gate for three-tap gestures

The decision gate, not model computation, dominates user-visible latency.

## Build and flash

Install the Arduino CLI and the `arduino:mbed_nano` core, then run:

```bash
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble firmware/runtime
arduino-cli upload -p /dev/cu.usbmodem1201 \
  --fqbn arduino:mbed_nano:nano33ble firmware/runtime
```

Run the game with:

```bash
python -m game.knock_gui_game --port /dev/cu.usbmodem1201
```

The game writes JSONL telemetry under `logs/game_sessions/`.

## Label provenance

The raw files preserve their original labels. During development, the quick
and slow two-tap gestures were swapped for better gameplay: quick became jump
and slow became dash. The public pipeline performs this conversion explicitly;
there are no filename edits or hidden class swaps. See `data/README.md`.

## License

MIT. See `LICENSE`.
