import unittest

import numpy as np

from asl_pipeline.gestures import FingerGestureSelector, count_extended_fingers
from asl_pipeline.language import WordSuggester


class WordSuggesterTests(unittest.TestCase):
    def test_hel_prefix_returns_demo_suggestions_in_rank_order(self):
        suggester = WordSuggester()
        self.assertEqual(suggester.suggestions("HEL"), ["hello", "help", "helmet"])

    def test_accept_replaces_only_the_current_partial_word(self):
        suggester = WordSuggester()
        updated, word = suggester.accept("HI HEL", 2)
        self.assertEqual(word, "help")
        self.assertEqual(updated, "HI help ")

    def test_short_prefix_and_trailing_space_have_no_suggestions(self):
        suggester = WordSuggester()
        self.assertEqual(suggester.suggestions("H"), [])
        self.assertEqual(suggester.suggestions("HELLO "), [])

    def test_invalid_suggestion_index_is_rejected(self):
        with self.assertRaises(ValueError):
            WordSuggester().accept("HEL", 4)


class FingerGestureTests(unittest.TestCase):
    def test_two_finger_gesture_must_be_held_and_released_before_reuse(self):
        selector = FingerGestureSelector(hold_seconds=0.65)
        self.assertIsNone(selector.update(2, 3, 1.0))
        self.assertIsNone(selector.update(2, 3, 1.64))
        self.assertEqual(selector.update(2, 3, 1.66), 2)
        self.assertIsNone(selector.update(2, 3, 2.5))
        selector.update(0, 3, 2.6)
        self.assertIsNone(selector.update(2, 3, 3.0))
        self.assertEqual(selector.update(2, 3, 3.66), 2)

    def test_gesture_cannot_choose_an_option_that_is_not_present(self):
        selector = FingerGestureSelector(hold_seconds=0.1)
        self.assertIsNone(selector.update(3, 2, 0.0))
        self.assertIsNone(selector.update(3, 2, 1.0))

    def test_finger_counter_counts_extended_non_thumb_fingers(self):
        points = np.zeros((21, 3), dtype=np.float32)
        points[0, :2] = (0.5, 0.9)
        # Index and middle are extended; ring and pinky are folded toward the wrist.
        points[6, :2], points[8, :2] = (0.45, 0.7), (0.45, 0.3)
        points[10, :2], points[12, :2] = (0.5, 0.65), (0.5, 0.2)
        points[14, :2], points[16, :2] = (0.55, 0.7), (0.52, 0.82)
        points[18, :2], points[20, :2] = (0.6, 0.72), (0.55, 0.82)
        self.assertEqual(count_extended_fingers(points), 2)

    def test_finger_counter_rejects_invalid_landmarks(self):
        with self.assertRaises(ValueError):
            count_extended_fingers(np.zeros((20, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
