# Reproducibility

## Deterministic stages

1. Read all files in `data/raw_legacy/` in sorted filename order.
2. Apply the explicit legacy-to-canonical label map.
3. Run the forgiving signal-quality screen.
4. Split each class by source file with Python seed 42.
5. Generate training-only augmentation with seed 42.
6. Fit the softmax model from a seeded NumPy initialization.
7. Quantize inputs and weights to INT8 and biases to INT32.
8. Evaluate the exact integer arithmetic used by the firmware.
9. Generate the Arduino header from `models/int8/knockkey_int8.npz`.
10. Replay the included live logs without treating model agreement as accuracy.

`make reproduce` performs all stages and compares the generated metrics with
the expected values at a tolerance of `1e-12`.

## Leakage prevention

The split occurs before augmentation and normalization. The source filename is
stored on every augmented row. `tests/test_repository.py` verifies that no held-
out filename appears in `data/augmented/augmented_features.csv`.

## Evaluation interpretation

The clean and noisy-stream benchmarks use held-out source files with known
labels. The noisy stream applies deterministic tempo, gap, strength, nuisance
peak, background impact and missed-peak variation to held-out examples.

The gameplay logs contain genuine continuous interaction but no explicit record
of the user's intended command. They are therefore used to demonstrate timing
distributions, same-count ambiguity and model/rule disagreement, not accuracy.

## Binary reproducibility

NumPy `.npz` containers may include ZIP metadata that differs across runs. The
arrays and reported metrics are deterministic; byte-for-byte archive identity
is not claimed. Raw-data SHA-256 checksums are provided in
`data/raw_manifest.sha256`.
