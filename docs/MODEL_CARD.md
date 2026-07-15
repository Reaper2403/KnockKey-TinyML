# Model Card

## Purpose

Classify table-tap temporal gestures locally on an Arduino Nano 33 BLE Sense to
control a small platform game.

## Classes

`jump`, `dash`, `shield`, `power`, `reject`.

## Input

Twenty-four features from the latest five detected IMU impacts in a rolling
three-second history: event count, ordered event times, inter-event gaps,
quick/long-gap counts, peak strengths and summary statistics.

## Model

Multinomial softmax regression trained with cross-entropy. Deployment uses 120
INT8 weights, 24 INT8 inputs and five INT32 biases. Inference is implemented as
120 integer multiply-accumulates; floating point is used only to turn logits
into human-readable confidence values.

## Training and evaluation

- 423 original captures.
- 269 recordings pass the forgiving rhythm-dependent quality screen.
- Deterministic source-file split with seed 42.
- 54 real recordings held out.
- 5,225 training rows after training-only augmentation.
- Exact integer inference is used in evaluation.

## Measured deployment

- 100 Hz sampling.
- 204 microseconds median inference.
- 233 microseconds p95 inference over 40 on-board runs.
- 120 integer MACs.
- Approximately 340 bytes of numeric model constants.
- Full firmware build: 99,064 bytes flash and 46,440 bytes global RAM.

## Limitations

The dataset comes primarily from one user and table setup. The noisy stream is
constructed from source-file-held-out real captures with deterministic timing,
amplitude and detector-artifact augmentation. The included live gameplay logs
are valuable qualitative evidence but do not contain ground-truth intent.
Cross-user and cross-surface validation remains future work.
