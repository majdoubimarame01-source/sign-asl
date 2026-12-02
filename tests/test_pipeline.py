from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from asl_pipeline.data import COORD_COLS, make_groups, sort_rows, split_by_group
from asl_pipeline.modeling import build_mlp, normalize_hands
from day2_prepare import assign_source_blocks, remove_failures
from day5_recuperation import MARGIN, SCALE, map_back
from day6_comparaison import build_comparison_masks


class DataHelpersTests(unittest.TestCase):
    def test_natural_sort_is_stable(self):
        rows = pd.DataFrame({
            "classe": ["A", "A", "A", "B"],
            "image": ["A10.jpg", "A2.jpg", "A1.jpg", "B1.jpg"],
        })
        sorted_rows = sort_rows(rows)
        self.assertEqual(sorted_rows["image"].tolist(), ["A1.jpg", "A2.jpg", "A10.jpg", "B1.jpg"])

    def test_source_blocks_include_images_that_failed_detection(self):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=workspace) as temp_dir:
            class_dir = Path(temp_dir) / "A"
            class_dir.mkdir()
            for index in range(10):
                (class_dir / f"A{index}.jpg").touch()
            # Deliberately repeat dataframe index labels: block IDs must still align by row position.
            rows = pd.DataFrame(
                {"classe": ["A", "A"], "image": ["A1.jpg", "A8.jpg"]}, index=[5, 5]
            )
            groups = make_groups(rows, n_blocks=2, source_dir=temp_dir)
            self.assertEqual(groups.tolist(), ["A_0", "A_1"])

    def test_prepare_assigns_blocks_before_failed_rows_are_removed(self):
        all_rows = pd.DataFrame({
            "classe": ["A"] * 10,
            "image": [f"A{index}.jpg" for index in range(10)],
        })
        clean_rows = all_rows.iloc[[1, 8]].reset_index(drop=True)
        groups = assign_source_blocks(clean_rows, all_rows, n_blocks=2)
        self.assertEqual(groups.tolist(), ["A_0", "A_1"])

    def test_split_by_group_keeps_blocks_whole_for_requested_ratios(self):
        rows = [
            {"classe": label, "_g": f"{label}_{block}", "statut": "ok"}
            for label in ("A", "B")
            for block in range(20)
        ]
        frame = pd.DataFrame(rows)
        expected_blocks = {
            (0.80, 0.10, 0.10): {"train": 16, "val": 2, "test": 2},
            (0.75, 0.15, 0.10): {"train": 15, "val": 3, "test": 2},
            (0.70, 0.15, 0.15): {"train": 14, "val": 3, "test": 3},
            (0.65, 0.15, 0.20): {"train": 13, "val": 3, "test": 4},
            (0.60, 0.20, 0.20): {"train": 12, "val": 4, "test": 4},
        }

        for (train_frac, val_frac, test_frac), counts in expected_blocks.items():
            with self.subTest(ratios=(train_frac, val_frac, test_frac)):
                split = split_by_group(
                    frame,
                    seed=0,
                    train_frac=train_frac,
                    val_frac=val_frac,
                    test_frac=test_frac,
                )
                assigned = frame.assign(split=split)
                self.assertEqual(set(assigned["split"]), {"train", "val", "test"})
                for _, block_rows in assigned.groupby("_g"):
                    self.assertEqual(block_rows["split"].nunique(), 1)
                for label_rows in assigned.groupby("classe"):
                    label, subset = label_rows
                    actual = subset.groupby("split")["_g"].nunique().to_dict()
                    self.assertEqual(actual, counts, label)

    def test_split_by_group_rejects_failed_detections(self):
        rows = pd.DataFrame([
            {"classe": "A", "_g": f"A_{block}", "statut": "ok"}
            for block in range(20)
        ])
        rows.loc[0, "statut"] = "fail"
        with self.assertRaisesRegex(ValueError, "invalid row"):
            split_by_group(rows)

    def test_comparison_excludes_recovered_rows_from_test_and_validation_blocks(self):
        source_rows = []
        for label in ("A", "B"):
            for index in range(40):
                method = "recuperee" if index in (1, 3, 4) else "original"
                source_rows.append({
                    "classe": label,
                    "image": f"{label}{index:03}.jpg",
                    "statut": "ok",
                    "methode": method,
                })
        source = pd.DataFrame(source_rows)
        reference = pd.DataFrame([
            {"classe": label, "image": f"{label}000.jpg", "split": "test"}
            for label in ("A", "B")
        ] + [
            {"classe": label, "image": f"{label}002.jpg", "split": "val"}
            for label in ("A", "B")
        ])

        available, test, val, train_a, train_b, info = build_comparison_masks(reference, source)
        self.assertEqual(int(test.sum()), 2)
        self.assertEqual(int(val.sum()), 2)
        self.assertGreater(int(train_b.sum()), int(train_a.sum()))
        self.assertEqual(info["recovered_excluded_from_reserved_blocks"], 4)
        for mask in (train_a, train_b):
            self.assertFalse(np.any(mask & test))
            self.assertFalse(np.any(mask & val))
        self.assertNotIn("A001.jpg", available.loc[train_b, "image"].tolist())
        self.assertNotIn("A003.jpg", available.loc[train_b, "image"].tolist())
        self.assertIn("A004.jpg", available.loc[train_b, "image"].tolist())


class FeatureAndRecoveryTests(unittest.TestCase):
    def test_normalization_is_translation_and_scale_invariant(self):
        points = np.arange(2 * 21 * 3, dtype=np.float32).reshape(2, 21, 3) / 100
        handedness = np.array([False, True])
        first = normalize_hands(points, handedness)
        second = normalize_hands(points * 3 + np.array([4, -2, 7], dtype=np.float32), handedness)
        np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)

    def test_mlp_output_has_one_logit_per_class(self):
        model = build_mlp(4).eval()
        with torch.no_grad():
            output = model(torch.zeros(3, 63))
        self.assertEqual(tuple(output.shape), (3, 4))

    def test_recovery_mapping_round_trips_original_coordinates(self):
        width, height = 100, 80
        px, py = int(width * SCALE * MARGIN), int(height * SCALE * MARGIN)
        original = np.array([[0.5, 0.25, 0.1], [0.2, 0.8, -0.05]], dtype=np.float32)
        padded_width = SCALE * width + 2 * px
        padded_height = SCALE * height + 2 * py
        transformed = np.empty_like(original)
        transformed[:, 0] = (original[:, 0] * SCALE * width + px) / padded_width
        transformed[:, 1] = (original[:, 1] * SCALE * height + py) / padded_height
        transformed[:, 2] = original[:, 2] * SCALE * width / padded_width
        restored = map_back(transformed, width, height, px, py)
        np.testing.assert_allclose(restored, original, rtol=1e-6, atol=1e-6)

    def test_prepare_removes_nan_and_infinite_landmarks(self):
        coordinates = np.ones((3, 63), dtype=np.float64)
        coordinates[1, 4] = np.nan
        coordinates[2, 7] = np.inf
        data = pd.DataFrame(coordinates, columns=COORD_COLS)
        data["image"] = ["A0.jpg", "A1.jpg", "A2.jpg"]
        data["classe"] = "A"
        data["statut"] = "ok"
        data["raison_echec"] = ""
        removed = []
        clean = remove_failures(data, removed)
        self.assertEqual(clean["image"].tolist(), ["A0.jpg"])
        self.assertEqual(len(removed), 2)
        self.assertEqual(removed[-1][2], "coordonnees_non_finies")


if __name__ == "__main__":
    unittest.main()
