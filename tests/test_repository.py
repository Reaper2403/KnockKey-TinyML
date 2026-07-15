import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from src.benchmark import rule_predict
from src.train import LABELS, LEGACY_TO_CANONICAL


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_raw_dataset_is_complete_and_internally_labeled(self):
        expected = {"dash": 81, "jump": 80, "shield": 40, "power": 121, "reject": 101}
        counts = Counter()
        paths = sorted((ROOT / "data/raw_legacy").glob("*.csv"))
        self.assertEqual(len(paths), 423)
        for path in paths:
            with path.open(newline="") as handle:
                first = next(csv.DictReader(handle))
            label = first["label"]
            counts[label] += 1
            self.assertTrue(path.name.endswith(f"_{label}.csv"))
        self.assertEqual(dict(counts), expected)

    def test_legacy_mapping_is_explicit(self):
        self.assertEqual(LEGACY_TO_CANONICAL["dash"], "jump")
        self.assertEqual(LEGACY_TO_CANONICAL["jump"], "dash")
        self.assertEqual(LABELS, ["jump", "dash", "shield", "power", "reject"])

    def test_rule_baseline_uses_canonical_game_actions(self):
        self.assertEqual(rule_predict([0.0, 0.30]), "jump")
        self.assertEqual(rule_predict([0.0, 0.90]), "dash")
        self.assertEqual(rule_predict([0.0, 0.35, 0.70]), "shield")
        self.assertEqual(rule_predict([0.0, 0.80, 1.05]), "power")

    def test_generated_model_artifacts_have_expected_shapes(self):
        float_model = np.load(ROOT / "models/float/knockkey_float.npz")
        int8_model = np.load(ROOT / "models/int8/knockkey_int8.npz")
        self.assertEqual(float_model["weights"].shape, (24, 5))
        self.assertEqual(int8_model["weights_int8"].shape, (24, 5))
        self.assertEqual(int8_model["weights_int8"].dtype, np.int8)
        self.assertEqual(int8_model["bias_int32"].dtype, np.int32)

    def test_augmented_rows_are_training_only(self):
        metrics = json.loads((ROOT / "models/metrics/training_metrics.json").read_text())
        held_out = set(metrics["test_files"])
        with (ROOT / "data/augmented/augmented_features.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), metrics["augmented_training_examples"])
        self.assertFalse(held_out.intersection(row["source_file"] for row in rows))


if __name__ == "__main__":
    unittest.main()
