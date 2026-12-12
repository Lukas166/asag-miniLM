"""Offline checks for evaluation integrity and the standalone Colab artifact."""
import ast
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import asag_v3_runtime as rt


def synthetic_data():
    frames = {}
    for subset in ("open_ended", "close_ended"):
        frames[subset] = pd.DataFrame([
            {"question": f"{subset} question {q}", "instructor_answer": f"reference {q}",
             "student_answer": f"answer {a} for {q}", "score_avg": float(a % 6)}
            for q in range(10) for a in range(6)])
    return frames


class DataIntegrityTests(unittest.TestCase):
    def test_split_is_repeatable_and_never_splits_question(self):
        data, _ = rt.prepare_data(synthetic_data())
        first, second = rt.split_by_question(data), rt.split_by_question(data)
        self.assertEqual(sum(map(len, first.values())), len(data))
        for name in first:
            self.assertEqual(first[name].row_id.tolist(), second[name].row_id.tolist())
        rt.assert_split_integrity(first)
        self.assertEqual(first["validation"].subset.nunique(), 2)

    def test_injected_question_overlap_is_rejected(self):
        data, _ = rt.prepare_data(synthetic_data())
        splits = rt.split_by_question(data)
        splits["test"] = pd.concat([splits["test"], splits["train"].iloc[:1]])
        with self.assertRaisesRegex(ValueError, "leakage"):
            rt.assert_split_integrity(splits)

    def test_exact_duplicates_removed_conflicting_labels_retained(self):
        frames = synthetic_data()
        original = frames["open_ended"].iloc[:1]
        conflict = original.copy()
        conflict["score_avg"] = 4.0
        frames["open_ended"] = pd.concat([frames["open_ended"], original, conflict], ignore_index=True)
        data, report = rt.prepare_data(frames)
        self.assertEqual(len(data), 121)
        self.assertEqual(report["subsets"][0]["exact_duplicates_removed"], 1)
        self.assertEqual(report["conflicting_answer_groups_retained"], 1)

    def test_missing_or_out_of_range_scores_stop_training(self):
        for invalid in (None, np.nan, np.inf, -1, 6):
            frames = synthetic_data()
            frames["open_ended"].loc[0, "score_avg"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rt.prepare_data(frames)

    def test_normalization_aliases_cannot_cross_groups(self):
        frames = synthetic_data()
        row = frames["open_ended"].iloc[[0]].copy()
        row["question"] = "  open_ended question 0  "
        frames["open_ended"] = pd.concat([frames["open_ended"], row], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "aliases"):
            rt.prepare_data(frames)


class CalibrationAndMiningTests(unittest.TestCase):
    def test_calibration_validation_is_out_of_question(self):
        # Full-data self-fit predicts 0.5; held-out groups instead receive the
        # opposite group's constant label, giving an OOF RMSE of 5.
        pred, calibration, rows = rt.fit_calibration(
            np.array([0.5, 0.5, 0.5, 0.5]), np.array([0., 0., 1., 1.]),
            np.array(["q1", "q1", "q2", "q2"]))
        self.assertIsNone(calibration)
        self.assertAlmostEqual(rows[1]["RMSE"], 5.0)
        np.testing.assert_array_equal(pred, np.full(4, 0.5))

    def test_calibration_needs_multiple_questions(self):
        with self.assertRaises(ValueError):
            rt.fit_calibration([0.1, 0.9], [0, 1], ["q1", "q1"])

    def test_calibration_preserves_raw_negative_cosines_and_clips_bounds(self):
        mapping = {"x": [-0.5, 0., 1.], "y": [0., 0.4, 1.]}
        np.testing.assert_allclose(rt.apply_calibration([-2, -0.25, 2], mapping), [0., 0.2, 1.])

    def test_hard_negatives_keep_human_labels_and_cap_count(self):
        data, _ = rt.prepare_data(synthetic_data())
        train = rt.split_by_question(data)["train"]
        original = train.copy(deep=True)
        similarities = 1 - train.score_avg.to_numpy() / 10
        weights, mined = rt.hard_negative_weights(train, similarities, max_fraction=0.1)
        self.assertGreater(len(mined), 0)
        self.assertLessEqual(len(mined), int(len(train) * 0.1))
        self.assertTrue((mined.score_avg <= 2).all())
        self.assertTrue(np.all(weights[train.row_id.isin(mined.row_id)] == 2))
        pd.testing.assert_frame_equal(train, original)
        pd.testing.assert_series_equal(mined.score_avg.sort_index(), train.loc[mined.index, "score_avg"].sort_index())

    def test_conflicting_answers_are_not_emphasized(self):
        frame = pd.DataFrame({"question_id": ["q"] * 4, "instructor_answer": ["r"] * 4,
                              "student_answer": ["same", "same", "other", "last"],
                              "score_avg": [0., 5., 1., 5.], "row_id": ["a", "b", "c", "d"]})
        weights, mined = rt.hard_negative_weights(frame, [0.99, 0.99, 0.95, 0.1], top_fraction=1)
        self.assertNotIn("a", mined.row_id.tolist())
        self.assertEqual(weights[0], 1)


class SelectionAndInferenceTests(unittest.TestCase):
    def rows(self):
        return [{"name": "mini", "kind": "minilm", "RMSE": 1.0, "p95_seconds": 0.1},
                {"name": "ce", "kind": "ce", "RMSE": 0.8, "p95_seconds": 0.6},
                {"name": "both", "kind": "ensemble", "RMSE": 0.79, "p95_seconds": 0.8}]

    def test_ensemble_needs_meaningful_gain(self):
        self.assertEqual(rt.select_candidate(self.rows())["name"], "ce")
        rows = self.rows()
        rows[-1]["RMSE"] = 0.76
        self.assertEqual(rt.select_candidate(rows)["name"], "both")

    def test_accuracy_does_not_silently_override_latency(self):
        rows = self.rows()
        rows[-1].update(RMSE=0.1, p95_seconds=4)
        self.assertEqual(rt.select_candidate(rows)["name"], "ce")
        with self.assertRaisesRegex(ValueError, "budget"):
            rt.select_candidate(rows, max_p95_seconds=0.01)

    def test_nearly_tied_single_models_prefer_speed(self):
        rows = self.rows()[:2]
        rows[0]["RMSE"] = 0.803
        self.assertEqual(rt.select_candidate(rows)["name"], "mini")

    def test_grade_contract_scale_rounding_and_bounds(self):
        scorer = object.__new__(rt.ASAGScorer)
        scorer.predict_normalized = lambda frame: np.array([0.98])
        self.assertEqual(scorer.grade("q", "r", "s", max_score=3.2, round_step=0.5), {"final_score": 3.0})
        self.assertEqual(scorer.grade("q", "r", "s", max_score=10), {"final_score": 9.8})
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.subTest(max_score=invalid), self.assertRaises(ValueError):
                scorer.grade("q", "r", "s", max_score=invalid)
        with self.assertRaises(ValueError):
            scorer.grade("q", "r", "<br>")

    def test_both_components_combine_using_exported_calibration(self):
        class CE:
            def predict(self, frame):
                return np.array([0.8, 0.2])

        class Mini:
            def similarities(self, frame):
                return np.array([0.5, -0.5])

        scorer = object.__new__(rt.ASAGScorer)
        scorer.ce, scorer.minilm, scorer.ce_weight = CE(), Mini(), 0.75
        scorer.config = {"minilm_calibration": {"x": [-0.5, 0.5], "y": [0., 1.]}}
        np.testing.assert_allclose(scorer.predict_normalized(pd.DataFrame(index=[0, 1])), [0.85, 0.15])

    def test_question_aware_input_keeps_roles(self):
        frame = pd.DataFrame([{"question": "Why?", "instructor_answer": "Because A.", "student_answer": "Because B."}])
        left, right = rt.pair_texts(frame)
        self.assertIn("Why?", left[0])
        self.assertNotIn("Because B.", left[0])
        self.assertEqual(right, ["Student answer: Because B."])
        self.assertNotIn("Why?", rt.pair_texts(frame, False)[0][0])


class NotebookArtifactTests(unittest.TestCase):
    def test_notebook_schema_code_and_embedded_runtime(self):
        notebook = nbformat.read(ROOT / "ASAG_NLI_QuestionAware_v3.ipynb", as_version=4)
        nbformat.validate(notebook)
        embedded = []
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source
            self.assertIsNone(cell.execution_count)
            self.assertEqual(cell.outputs, [])
            if source.startswith("%pip"):
                continue
            if source.startswith("%%writefile"):
                source = source.split("\n", 1)[1]
                embedded.append(source)
            ast.parse(source, filename=f"notebook_cell_{index}")
        self.assertEqual(embedded, [(ROOT / "asag_v3_runtime.py").read_text(encoding="utf-8").strip() + "\n"])

    def test_generated_notebook_matches_builder(self):
        spec = importlib.util.spec_from_file_location("builder", ROOT / "build_asag_v3_notebook.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        recorded = json.loads((ROOT / "ASAG_NLI_QuestionAware_v3.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(recorded["cells"], builder.CELLS)


if __name__ == "__main__":
    unittest.main()
