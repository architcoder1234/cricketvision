"""Focused smoke tests for the compact cricket face matcher."""

from __future__ import annotations

import unittest
import csv
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

import face_engine
import download_commons_dataset


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
EMBEDDINGS_FILE = ROOT / "embeddings_train_only.npz"


def read_rgb(relative_path: str) -> np.ndarray:
    image = cv2.imread(str(ROOT / relative_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read test image: {relative_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class FaceEngineSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if EMBEDDINGS_FILE.is_file():
            cls.known_faces = face_engine.load_embeddings(EMBEDDINGS_FILE)
        else:
            cls.known_faces = face_engine.build_embeddings_from_dataset(DATASET_DIR)
        if not cls.known_faces:
            raise RuntimeError("No train-only player embeddings are available.")

    def test_held_out_virat_image_matches(self) -> None:
        image = read_rgb("dataset/virat_kohli/virat_batting.jpg")
        matches = face_engine.identify_faces(image, self.known_faces)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["name"], "virat_kohli")
        self.assertGreaterEqual(matches[0]["similarity"], face_engine.MIN_COSINE_SIMILARITY)

    def test_unknown_person_is_rejected(self) -> None:
        image = read_rgb("evaluation_samples/unknown_person.jpg")
        matches = face_engine.identify_faces(image, self.known_faces)
        self.assertEqual(len(matches), 1)
        self.assertIsNone(matches[0]["name"])
        self.assertLess(matches[0]["similarity"], face_engine.MIN_COSINE_SIMILARITY)

    def test_group_photo_detects_multiple_faces(self) -> None:
        image = read_rgb("dataset/hardik_pandya/hardik_2020.jpg")
        faces = face_engine.detect_faces(image)
        self.assertGreaterEqual(len(faces), 2)

    def test_plain_image_has_no_detected_faces(self) -> None:
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        self.assertEqual(face_engine.detect_faces(image), [])

    def test_invalid_image_shape_is_rejected(self) -> None:
        image = np.zeros((64, 64, 1), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Expected a grayscale, RGB, or RGBA image"):
            face_engine.detect_faces(image)


class DatasetDownloaderTests(unittest.TestCase):
    def test_commons_download_selections_match_manifest_sources(self) -> None:
        manifest_path = ROOT / "dataset_manifest.csv"
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = [
                row for row in csv.DictReader(file)
                if "commons.wikimedia.org" in row["source_url"]
            ]

        selections = {
            (player, filename): (title, split)
            for player, title, split, filename in download_commons_dataset.SELECTIONS
        }
        self.assertEqual(len(selections), len(rows))
        for row in rows:
            filename = Path(row["image_path"]).name
            title = unquote(row["source_url"].rsplit("/", 1)[-1]).replace("_", " ")
            if not title.startswith("File:"):
                title = "File:" + title
            self.assertEqual(
                selections[(row["player"], filename)],
                (title, row["split"]),
                msg=f"Downloader selection disagrees with {row['image_path']}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
