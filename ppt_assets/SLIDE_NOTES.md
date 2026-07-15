# Presentation slide notes

## Slide 1: Data acquisition and augmentation

- Collected 423 guided 4-second IMU clips at 100 Hz using the Arduino Nano 33 BLE Sense.
- Used five classes: jump (quick pair), dash (slow pair), shield (even triple), power (long-short triple), and reject.
- Applied a forgiving, class-aware quality screen: 269 recordings were usable; normal human force and timing variation was retained.
- Split by source file before augmentation with deterministic seed 42; 54 real recordings were held out.
- Expanded only the training split to 5,225 examples using timing jitter, class-valid gap sampling, impact gain/variation, nuisance peaks, and detector artifacts.
- Extracted the same 24 ordered timing and impact features in training and firmware.
- Preserved raw filenames and documented the legacy label swap explicitly: legacy dash became canonical jump, and legacy jump became canonical dash.

Speaker line: "Augmentation was constrained by gesture semantics. We changed how a person performs a valid gesture, not what the gesture means."

## Slide 2: Why TinyML

- This is temporal gesture recognition, not knock counting: jump and dash both contain two taps; shield and power both contain three.
- Signal processing detects candidate impacts, but fixed thresholds must hand-code every timing, force, and nuisance interaction.
- On a noisy 1,080-action joined stream, count only reached 52.9%, basic rules 66.9%, filtered rules 84.4%, and the exact deployed INT8 model 88.3%.
- For the critical shield-versus-power pair, filtered rules reached 91.7% and the model reached 93.8%.
- TinyML provides the strongest measured robustness while keeping raw IMU data local and requiring no network connection.

Speaker line: "Rules are a useful detector and baseline. The model earns its place by learning the boundary among same-count rhythms under realistic variation."

## Slide 3: Edge performance

- Architecture: 3-second rolling IMU peak history to 24 ordered timing/impact features to multinomial softmax regression to five actions.
- Loss: multiclass softmax cross-entropy.
- Full integer deployment: 24 INT8 inputs, 120 INT8 weights, five INT32 biases.
- Input quantization scale: 0.015625; weight quantization scale: 0.04709115.
- Compute: 120 integer multiply-accumulates per inference; no FFT and no TensorFlow runtime required.
- Model constants: approximately 340 bytes.
- Measured on board over 40 runs: 204 microseconds median and 233 microseconds p95.
- Full firmware: 99,064 bytes flash (10%) and 46,440 bytes global RAM (17%).
- Quantization retained 100% accuracy on 54 clean held-out recordings.
- User-visible latency is dominated by the 300 ms temporal decision gate, not the 0.204 ms inference.

## Slide 4: Milestones achieved - 15-point tier

- Delivered a complete embedded ML system: sensing, guided collection, quality control, training, quantization, deployment, and interactive game.
- Redesigned the task from trivial knock counting to five-class, same-count temporal gesture recognition.
- Built an original labeled dataset: 423 raw recordings, with immutable provenance and explicit canonical label mapping.
- Designed class-aware, training-only augmentation and expanded the usable training data to 5,225 examples without test leakage.
- Compared count-only, basic-rule, filtered-rule, float-model, and exact deployed-INT8 inference on a reproducible noisy stream.
- Demonstrated a measurable ML advantage: 88.3% versus 84.4% for the strongest rule baseline and 52.9% for count only.
- Achieved full INT8 edge inference at 204 microseconds median with approximately 340 bytes of model constants.
- Integrated live model outputs into a meaningful game with jump, dash, shield, power, enemies, pits, health, coins, and session logging.
- Published a fully reproducible public repository containing raw and augmented data, models, firmware, game, logs, tests, and CI.
- Therefore, the project satisfies the full 15-point tier: ambitious scope, complete implementation, quantitative evaluation, edge deployment, and reproducibility.

## What we struggled with and learned

- Fixed 3-4 second capture windows initially contained too much silence and made continuous play sluggish.
- Single-versus-double knock classes made the first concept easy to solve by counting, so the scope was changed to same-count temporal gestures.
- Shield and power were confused because both contain three impacts; their distinction depends on ordered gaps, not event count.
- Early random window augmentation could distort class meaning. The corrected method samples only within class-valid rhythm ranges.
- Augmentation must happen after the source-file split; otherwise variants of one recording can leak into both train and test sets.
- Host feature extraction initially differed from firmware timing. Deployment-parity features and exact INT8 benchmarking corrected this.
- Quantized accuracy alone is insufficient: the exact integer arithmetic, state machine, decision gate, and noisy stream must all be benchmarked together.
- The best design is hybrid: signal processing proposes clean impact events; TinyML classifies the temporal pattern; game logic validates whether an action is currently usable.
- More synthetic data is not automatically better. Useful augmentation models real human and detector variation while preserving class identity.
- The main remaining limitation is user/table diversity; cross-user and cross-surface evaluation is the next step.
