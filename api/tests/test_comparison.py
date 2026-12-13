"""Check the comparison contract and score handling without loading checkpoints."""

import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

from api import main as service


class ComparisonTests(unittest.TestCase):
    def request(self, **overrides):
        values = {
            "question": "What is recursion?",
            "reference_answer": "A function that calls itself.",
            "student_answer": "A function invokes itself.",
            "max_score": 5,
        }
        values.update(overrides)
        return service.CompareRequest(**values)

    def test_returns_independent_scores_and_passes_question_to_deberta(self):
        scorer = Mock()
        scorer.grade.return_value = {"final_score": 1.17}
        with (
            patch.object(service, "_deberta_scorer", scorer),
            patch.object(service, "_score", return_value=(0.26, 3.0)) as minilm,
            patch.object(service, "ROUND_STEP", 0.5),
            patch.object(service, "MIN_SCORE_THRESHOLD", 0),
        ):
            result = service.compare(self.request())

        self.assertEqual(result.model_dump(), {
            "max_score": 5.0,
            "minilm": {"similarity": 0.26, "final_score": 3.0},
            "deberta": {"final_score": 1.0},
        })
        minilm.assert_called_once_with(
            "A function that calls itself.", "A function invokes itself.", 5.0
        )
        scorer.grade.assert_called_once_with(
            question="What is recursion?",
            reference_answer="A function that calls itself.",
            student_answer="A function invokes itself.",
            max_score=5.0,
            round_step=0.0,
        )

    def test_minilm_calibration_still_maps_similarity_before_rounding(self):
        embeddings = np.array([[1.0, 0.0], [0.26, math.sqrt(1 - 0.26 ** 2)]])
        calibration = {"x": [0.18, 0.31], "y": [0.58125, 0.58125]}
        with (
            patch.object(service, "_encode", return_value=embeddings),
            patch.object(service, "_calibration", calibration),
            patch.object(service, "ROUND_STEP", 0.5),
            patch.object(service, "MIN_SCORE_THRESHOLD", 0),
        ):
            similarity, score = service._score("reference", "student", 5)
        self.assertAlmostEqual(similarity, 0.26)
        self.assertEqual(score, 3.0)

    def test_continuous_scores_and_threshold_are_supported(self):
        with (
            patch.object(service, "ROUND_STEP", 0),
            patch.object(service, "MIN_SCORE_THRESHOLD", 0),
        ):
            self.assertEqual(service._finalize_score(1.17, 5), 1.17)
        with (
            patch.object(service, "ROUND_STEP", 0.5),
            patch.object(service, "MIN_SCORE_THRESHOLD", 1.2),
        ):
            self.assertEqual(service._finalize_score(1.17, 5), 0)

    def test_missing_deberta_returns_service_unavailable(self):
        with patch.object(service, "_deberta_scorer", None):
            with self.assertRaises(HTTPException) as error:
                service.compare(self.request())
        self.assertEqual(error.exception.status_code, 503)

    def test_question_is_required_only_for_comparison(self):
        values = self.request().model_dump(exclude={"question"})
        service.GradeRequest(**values)
        with self.assertRaises(ValidationError):
            service.CompareRequest(**values)

    def test_rejects_text_empty_after_cleaning(self):
        for field in ("question", "reference_answer", "student_answer"):
            for value in ("   ", "<br>", "&lt;br&gt;"):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValidationError):
                        self.request(**{field: value})

    def test_rejects_nonfinite_grading_scales(self):
        for value in (float("nan"), float("inf"), -1, 0):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.request(max_score=value)


if __name__ == "__main__":
    unittest.main()
