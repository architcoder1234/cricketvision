"""Additional audit tests for face matching, validation, and leakage prevention."""

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import evaluate_model
import face_engine
import validate_dataset


ROOT = Path(__file__).resolve().parent


def _has_manifest_images() -> bool:
    manifest_path = ROOT / "dataset_manifest.csv"
    if not manifest_path.is_file():
        return False
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    return bool(rows) and all(
        (ROOT / row["image_path"]).is_file()
        for row in rows
        if row.get("image_path")
    )


class CricketAuditTests(unittest.TestCase):
    def test_top_matches_and_borderline_flag(self):
        if not face_engine.models_available() or not (ROOT / "dataset/virat_kohli/virat_batting.jpg").is_file():
            self.skipTest("requires ONNX models and the excluded sample dataset")
        embeddings_path = ROOT / "embeddings_train_only.npz"
        if embeddings_path.is_file():
            known = face_engine.load_embeddings(embeddings_path)
        else:
            known = face_engine.build_embeddings_from_dataset(ROOT / "dataset")
        if not known:
            self.skipTest("requires valid training face embeddings")
        img = cv2.imread("dataset/virat_kohli/virat_batting.jpg", cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        matches = face_engine.identify_faces(rgb, known)
        self.assertTrue(len(matches) >= 1)
        first = matches[0]
        self.assertIn("top_matches", first)
        self.assertEqual(len(first["top_matches"]), 3)
        # Set threshold right next to similarity to trigger borderline warning
        near_matches = face_engine.identify_faces(rgb, known, threshold=float(first["similarity"]) - 0.01)
        self.assertTrue(near_matches[0]["borderline"])

    def test_validate_dataset_detects_corrupt_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dataset"
            for player in validate_dataset.PLAYERS:
                (ds / player).mkdir(parents=True)
            corrupt = ds / "virat_kohli" / "bad.jpg"
            corrupt.write_bytes(b"not-a-real-jpeg")
            manifest = root / "dataset_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_path", "player", "source_url", "creator", "license", "download_date", "split"])
                w.writerow(["dataset/virat_kohli/bad.jpg", "virat_kohli", "https://example.com", "me", "CC0", "2026-01-01", "train"])
            problems = validate_dataset.validate_dataset(dataset_dir=ds, manifest_path=manifest)
            self.assertTrue(any("Unreadable image" in p for p in problems))

    def test_validate_dataset_detects_near_duplicate_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dataset"
            for player in validate_dataset.PLAYERS:
                (ds / player).mkdir(parents=True)
            # Create a gradient image and a resized copy (different SHA-256, same dHash)
            arr = np.tile(np.arange(0, 256, dtype=np.uint8), (128, 1))
            im1 = Image.fromarray(arr).convert("RGB")
            im2 = im1.resize((120, 64))
            p1 = ds / "virat_kohli" / "a.jpg"
            p2 = ds / "virat_kohli" / "b.jpg"
            im1.save(p1, quality=95)
            im2.save(p2, quality=70)
            manifest = root / "dataset_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_path", "player", "source_url", "creator", "license", "download_date", "split"])
                w.writerow(["dataset/virat_kohli/a.jpg", "virat_kohli", "https://example.com", "me", "CC0", "2026-01-01", "train"])
                w.writerow(["dataset/virat_kohli/b.jpg", "virat_kohli", "https://example.com", "me", "CC0", "2026-01-01", "test"])
            problems = validate_dataset.validate_dataset(dataset_dir=ds, manifest_path=manifest)
            self.assertTrue(any("Near-duplicate" in p for p in problems))

    def test_build_embeddings_excludes_test_split(self):
        if not (ROOT / "dataset/virat_kohli/virat_batting.jpg").is_file():
            self.skipTest("requires the excluded sample dataset")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "dataset"
            (ds / "virat_kohli").mkdir(parents=True)
            # Put a real face ONLY in test split, none in train split -> should yield 0 embeddings
            test_img = Path("dataset/virat_kohli/virat_batting.jpg").read_bytes()
            (ds / "virat_kohli" / "only_test.jpg").write_bytes(test_img)
            manifest = root / "dataset_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_path", "player", "source_url", "creator", "license", "download_date", "split"])
                w.writerow(["dataset/virat_kohli/only_test.jpg", "virat_kohli", "https://example.com", "me", "CC0", "2026-01-01", "test"])
            embeddings = face_engine.build_embeddings_from_dataset(ds)
            self.assertEqual(embeddings, {})

    def test_evaluation_reports_precision_recall_and_unknown_rate(self):
        if not face_engine.models_available() or not _has_manifest_images():
            self.skipTest("requires ONNX models and all images listed in dataset_manifest.csv")
        results, summary = evaluate_model.run_evaluation()
        self.assertIn("unknown_rejection_rate", summary)
        per_player = evaluate_model.make_per_player_summary(results)
        self.assertIn("precision", per_player[0])
        self.assertIn("recall", per_player[0])
        self.assertIn("f1", per_player[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
