"""Check the explanation data without loading checkpoints."""

import unittest
from unittest.mock import patch

import numpy as np

from api import main as service


class ExplanationTests(unittest.TestCase):
    def test_curve_spans_zero_to_one_on_the_request_scale(self):
        calibration = {"x": [0.2, 0.6], "y": [0.1, 0.9]}
        with patch.object(service, "_calibration", calibration):
            similarity, score = service._calibration_curve(10)
        self.assertEqual(similarity, [0.0, 0.2, 0.6, 1.0])
        self.assertEqual(score, [1.0, 1.0, 9.0, 9.0])

    def test_typical_scores_are_scaled_and_optional(self):
        reference = {"similarity": [0.0, 1.0], "low": [0.2, 0.8], "high": [0.6, 1.0], "neighbors": 40}
        with patch.object(service, "_reference_scores", reference):
            band = service._typical_scores(10)
        self.assertEqual((band.low, band.high, band.neighbors), ([2.0, 8.0], [6.0, 10.0], 40))
        with patch.object(service, "_reference_scores", None):
            self.assertIsNone(service._typical_scores(10))

    def test_word_effect_is_the_similarity_lost_without_the_word(self):
        # Rows: reference, full answer, answer without "stack", answer without "pops".
        embeddings = np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.8, 0.6]])
        with patch.object(service, "_encode", return_value=embeddings) as encode:
            effects = service._word_effects("reference", "stack   pops")
        encode.assert_called_once_with(["reference", "stack pops", "pops", "stack"])
        self.assertEqual([item.word for item in effects], ["stack", "pops"])
        self.assertAlmostEqual(effects[0].effect, 0.2)
        self.assertAlmostEqual(effects[1].effect, 0.0)

    def test_word_effects_skip_single_words_and_long_answers(self):
        long_answer = "word " * (service.MAX_EXPLAIN_WORDS + 1)
        with patch.object(service, "_encode") as encode:
            self.assertEqual(service._word_effects("reference", "stack"), [])
            self.assertEqual(service._word_effects("reference", long_answer), [])
        encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
