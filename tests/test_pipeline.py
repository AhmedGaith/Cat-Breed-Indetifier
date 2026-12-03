"""Small, dependency-free tests for the deterministic pipeline pieces."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src import config
from src.prepare import allocate_counts
from src.train import cap_per_class


class AllocateCountsTest(unittest.TestCase):
    def test_counts_sum_to_total(self) -> None:
        for n in range(1, 500):
            counts = allocate_counts(n)
            self.assertEqual(sum(counts), n)
            self.assertTrue(all(value >= 0 for value in counts))

    def test_minimum_support(self) -> None:
        self.assertEqual(allocate_counts(1), (1, 0, 0))
        self.assertEqual(allocate_counts(2), (1, 0, 1))
        self.assertEqual(allocate_counts(3), (2, 0, 1))
        for n in range(4, 100):
            train, val, test = allocate_counts(n)
            self.assertGreaterEqual(train, 1)
            self.assertGreaterEqual(val, 1)
            self.assertGreaterEqual(test, 1)

    def test_large_class_ratio(self) -> None:
        train, val, test = allocate_counts(1000)
        self.assertAlmostEqual(train / 1000, 0.70, places=2)
        self.assertAlmostEqual(val / 1000, 0.15, places=2)
        self.assertAlmostEqual(test / 1000, 0.15, places=2)


class CapPerClassTest(unittest.TestCase):
    def test_cap_and_determinism(self) -> None:
        labels = np.repeat(np.arange(20), 50)
        first = cap_per_class(labels, cap=10, seed=42)
        second = cap_per_class(labels, cap=10, seed=42)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(len(first), 20 * 10)
        selected_counts = np.bincount(labels[first], minlength=20)
        self.assertTrue((selected_counts <= 10).all())

    def test_small_classes_are_kept_whole(self) -> None:
        labels = np.repeat(np.arange(5), 3)
        selected = cap_per_class(labels, cap=10, seed=42)
        self.assertEqual(len(selected), 15)


class RealSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = config.MANIFEST_DIR / "clean_manifest.csv"
        if not path.exists():
            raise unittest.SkipTest("clean_manifest.csv not prepared yet")
        cls.manifest = pd.read_csv(
            path,
            dtype={"group_id": str, "duplicate_group": str},
            low_memory=False,
        )

    def test_no_group_crosses_splits(self) -> None:
        for column in ("group_id", "duplicate_group"):
            crossing = self.manifest.groupby(column)["split"].nunique()
            self.assertEqual(crossing.max(), 1)

    def test_split_ratios(self) -> None:
        shares = self.manifest["split"].value_counts(normalize=True)
        for name, expected in (
            ("train", config.TRAIN_RATIO),
            ("val", config.VAL_RATIO),
            ("test", config.TEST_RATIO),
        ):
            self.assertAlmostEqual(float(shares[name]), expected, places=2)

    def test_all_labels_present(self) -> None:
        split_summary = config.MANIFEST_DIR / "split_summary.json"
        if not split_summary.exists():
            self.skipTest("split_summary.json not prepared yet")
        import json

        expected = json.loads(split_summary.read_text(encoding="utf-8"))["classes"]
        self.assertEqual(self.manifest["label"].nunique(), expected)


if __name__ == "__main__":
    unittest.main()
