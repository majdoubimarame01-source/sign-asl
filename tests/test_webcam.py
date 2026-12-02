import unittest
import tempfile
from pathlib import Path

import joblib
import numpy as np
import torch

from asl_pipeline.webcam import (
    LetterController,
    LetterVerifier,
    load_classifier,
    predict_landmarks,
    supported_demo_class,
)


class FixedProbabilityModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        return np.tile(np.array([[0.2, 0.8]], dtype=np.float64), (len(features), 1))


class LetterControllerTests(unittest.TestCase):
    def test_joblib_classifier_bundle_loads_for_webcam(self):
        bundle = {
            "model_type": "sklearn",
            "estimator": FixedProbabilityModel(),
            "mean": np.zeros(63, dtype=np.float32),
            "std": np.ones(63, dtype=np.float32),
            "classes": ["A", "B"],
            "n_classes": 2,
        }
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=workspace) as temp_dir:
            model_path = Path(temp_dir) / "fixed_model.joblib"
            joblib.dump(bundle, model_path)
            model, mean, std, classes = load_classifier(model_path, torch.device("cpu"))
        self.assertEqual(classes, ["A", "B"])
        self.assertEqual(mean.shape, (63,))
        self.assertEqual(std.shape, (63,))
        self.assertEqual(model.predict_proba(np.zeros((1, 63))).argmax(), 1)

    def test_sklearn_probability_model_can_predict_a_webcam_landmark_sample(self):
        points = np.random.default_rng(0).normal(size=(21, 3)).astype(np.float32)
        label, confidence = predict_landmarks(
            FixedProbabilityModel(), np.zeros(63, dtype=np.float32),
            np.ones(63, dtype=np.float32), ["A", "B"], points, "Right", None,
        )
        self.assertEqual(label, "B")
        self.assertAlmostEqual(confidence, 0.8)

    def test_dynamic_letters_are_outside_the_static_demo(self):
        self.assertFalse(supported_demo_class("J"))
        self.assertFalse(supported_demo_class("Z"))
        self.assertTrue(supported_demo_class("A"))
        self.assertTrue(supported_demo_class("del"))

    def test_ten_second_verification_prompts_adjustment_then_commits_matching_letter(self):
        verifier = LetterVerifier(threshold=0.8, stable_seconds=1.0, duration_seconds=10.0)
        controller = LetterController(threshold=0.8, stable_seconds=1.0)
        verifier.start("A", 0.0)
        wrong = verifier.update("B", 0.95, 1.0)
        self.assertEqual(wrong.status, "mismatch")
        self.assertEqual(wrong.detected, "B")

        self.assertEqual(verifier.update("A", 0.95, 2.0).status, "matching")
        self.assertEqual(verifier.update("A", 0.95, 2.99).status, "matching")
        success = verifier.update("A", 0.95, 3.01)
        self.assertEqual(success.status, "success")
        self.assertTrue(success.committed)
        controller.commit_verified(success.target)
        self.assertEqual(controller.text, "A")

    def test_verification_times_out_after_ten_seconds(self):
        verifier = LetterVerifier(threshold=0.8, stable_seconds=1.0, duration_seconds=10.0)
        verifier.start("C", 100.0)
        self.assertEqual(verifier.update("O", 0.9, 109.9).status, "mismatch")
        timed_out = verifier.update("O", 0.9, 110.0)
        self.assertEqual(timed_out.status, "timeout")
        self.assertFalse(verifier.active)


    def test_confident_letter_commits_after_full_stability_window(self):
        controller = LetterController(threshold=0.8, stable_seconds=1.0)
        self.assertEqual(controller.update("A", 0.9, 10.0).status, "stabilizing")
        self.assertEqual(controller.update("A", 0.9, 10.99).text, "")
        committed = controller.update("A", 0.9, 11.01)
        self.assertEqual(committed.committed, "A")
        self.assertEqual(committed.text, "A")

    def test_low_confidence_is_rejected_and_same_letter_requires_neutral_gap(self):
        controller = LetterController(threshold=0.8, stable_seconds=0.1, rearm_seconds=0.3)
        rejected = controller.update("B", 0.79, 1.0)
        self.assertEqual(rejected.status, "uncertain")
        self.assertEqual(rejected.text, "")

        controller.update("B", 0.95, 2.0)
        controller.update("B", 0.95, 2.11)
        self.assertEqual(controller.text, "B")
        controller.update("B", 0.95, 2.3)
        self.assertEqual(controller.text, "B")
        controller.update(None, 0.0, 3.0, hand_present=False)
        controller.update(None, 0.0, 3.31, hand_present=False)
        controller.update("B", 0.95, 3.4)
        repeated = controller.update("B", 0.95, 3.51)
        self.assertEqual(repeated.text, "BB")

    def test_delete_class_and_keyboard_controls_edit_text(self):
        controller = LetterController(threshold=0.5, stable_seconds=0.1)
        controller.update("H", 0.9, 1.0)
        controller.update("H", 0.9, 1.11)
        controller.update("I", 0.9, 2.0)
        controller.update("I", 0.9, 2.11)
        self.assertEqual(controller.text, "HI")
        controller.update("del", 0.9, 3.0)
        deleted = controller.update("del", 0.9, 3.11)
        self.assertEqual(deleted.text, "H")
        controller.add_space()
        self.assertEqual(controller.text, "H ")
        controller.backspace()
        self.assertEqual(controller.text, "H")
        controller.reset()
        self.assertEqual(controller.text, "")


if __name__ == "__main__":
    unittest.main()
