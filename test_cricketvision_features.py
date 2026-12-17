"""Tests for CricketVision condition experiments, image quality checks, and failure logging."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import condition_testing
import face_engine
import failure_logger
import validate_dataset


class CricketVisionFeatureTests(unittest.TestCase):
    def test_condition_experiments_include_all_5_conditions(self):
        manifest_path = Path("dataset_manifest.csv")
        if not face_engine.models_available() or not manifest_path.is_file():
            self.skipTest("requires ONNX models and the excluded dataset")
        known = face_engine.build_embeddings_from_dataset(Path("dataset"))
        if not known:
            self.skipTest("requires usable train-split face images")
        rows = condition_testing.run_condition_experiments(known)
        self.assertEqual(len(rows), 5)
        names = [r["Condition"] for r in rows]
        self.assertIn("Original", names)
        self.assertIn("Rotated (+15°)", names)
        self.assertGreater(rows[0]["Test Images"], 0)

    def test_unknown_condition_raises_value_error(self):
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            condition_testing._apply_condition(dummy, "InvalidCondition")

    def test_annotate_frame_draws_without_changing_shape(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        matches = [
            {"box": (10, 20, 40, 40), "name": "virat_kohli", "similarity": 0.62},
            {"box": (70, 20, 40, 40), "name": None, "similarity": 0.21},
        ]
        out = face_engine.annotate_frame(frame, matches, {"virat_kohli": "Virat Kohli"})
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_inspect_image_quality_valid_and_invalid(self):
        if not Path("dataset/virat_kohli/virat_batting.jpg").is_file():
            self.skipTest("requires the excluded sample dataset")
        q = validate_dataset.inspect_image_quality("dataset/virat_kohli/virat_batting.jpg")
        self.assertGreater(q["width"], 0)
        self.assertGreater(q["height"], 0)
        self.assertIn(q["quality_note"], {"Good", "Low resolution", "Low sharpness"})

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jpg"
            bad.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                validate_dataset.inspect_image_quality(bad)

    def test_failure_logger_sqlite_persistence_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "failures.sqlite3"
            with self.assertRaises(ValueError):
                failure_logger.log_failure("x.jpg", "BadCategory", "A", "B", db_path=db)

            failure_logger.log_failure(
                "sample.jpg",
                "Difficult image conditions",
                "Virat Kohli",
                "Unknown",
                0.312,
                "Side angle + dim lighting",
                db_path=db,
            )
            rows = failure_logger.load_failures(db_path=db)
            self.assertEqual(len(rows), 1)
            summary = failure_logger.failure_summary(db_path=db)
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["Difficult image conditions"], 1)

    def test_app_live_analysis_quick_pick_and_pages_render(self):
        from streamlit.testing.v1 import AppTest

        if not face_engine.models_available():
            self.skipTest("requires ONNX models")
        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()
        self.assertFalse(at.exception)
        if not Path("dataset").exists():
            self.assertTrue(
                any("No valid player training images are available" in item.value for item in at.warning)
            )
        quick_btns = [b for b in at.button if b.key and b.key.startswith("cv_qbtn_") and b.key != "cv_qbtn_reset"]
        if quick_btns:
            quick_btns[0].click().run()
            self.assertFalse(at.exception)
        for page in (
            "Live Webcam",
            "Similarity Explorer",
            "Player Gallery",
            "Dataset Lab",
            "Evaluation & Conditions",
            "Failure Analysis",
            "Live Analysis",
        ):
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, f"page failed to render: {page}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
