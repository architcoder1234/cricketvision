"""Tests for missing, partial, corrupt, and unsupported dataset assets."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import validate_dataset


MANIFEST_FIELDS = [
    "image_path",
    "player",
    "source_url",
    "creator",
    "license",
    "download_date",
    "split",
]


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.dataset = self.root / "dataset"
        self.manifest = self.root / "dataset_manifest.csv"

    def write_manifest(self, rows=()):
        with self.manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def manifest_row(image_path, player="virat_kohli", split="train"):
        return {
            "image_path": image_path,
            "player": player,
            "source_url": "https://example.test/verified-source",
            "creator": "Test creator",
            "license": "CC0",
            "download_date": "2026-01-01",
            "split": split,
        }

    def test_empty_dataset_reports_all_missing_player_folders(self):
        self.write_manifest()

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        for player in validate_dataset.PLAYERS:
            self.assertIn(f"Missing player folder: {player}", problems)

    def test_partial_dataset_reports_missing_folders_and_manifest_files(self):
        player_folder = self.dataset / "virat_kohli"
        player_folder.mkdir(parents=True)
        image_path = player_folder / "train.png"
        Image.new("RGB", (16, 16), "white").save(image_path)
        missing_path = "dataset/virat_kohli/missing-test.png"
        self.write_manifest([
            self.manifest_row("dataset/virat_kohli/train.png"),
            self.manifest_row(missing_path, split="test"),
        ])

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertIn(f"Manifest image does not exist: {missing_path}", problems)
        for player in validate_dataset.PLAYERS[1:]:
            self.assertIn(f"Missing player folder: {player}", problems)

    def test_unlisted_image_is_reported_against_manifest(self):
        player_folder = self.dataset / "virat_kohli"
        player_folder.mkdir(parents=True)
        unlisted_path = player_folder / "unlisted.png"
        Image.new("RGB", (16, 16), "white").save(unlisted_path)
        self.write_manifest()

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertIn(
            "Image is not listed in the manifest: dataset/virat_kohli/unlisted.png",
            problems,
        )

    def test_manifest_reference_outside_dataset_is_reported(self):
        outside_path = self.root / "outside.png"
        Image.new("RGB", (16, 16), "white").save(outside_path)
        self.write_manifest([self.manifest_row("outside.png")])

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertIn("Manifest image is outside the dataset directory: outside.png", problems)

    def test_corrupt_image_is_reported_by_path_without_crashing(self):
        player_folder = self.dataset / "virat_kohli"
        player_folder.mkdir(parents=True)
        corrupt_path = player_folder / "corrupt.jpg"
        corrupt_path.write_bytes(b"not an image")
        self.write_manifest([self.manifest_row("dataset/virat_kohli/corrupt.jpg")])

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertTrue(any("Unreadable image" in problem and "corrupt.jpg" in problem for problem in problems))

    def test_unsupported_image_format_is_reported(self):
        player_folder = self.dataset / "virat_kohli"
        player_folder.mkdir(parents=True)
        unsupported_path = player_folder / "image.bmp"
        Image.new("RGB", (16, 16), "white").save(unsupported_path)
        self.write_manifest([self.manifest_row("dataset/virat_kohli/image.bmp")])

        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertTrue(
            any("Unsupported image format" in problem and "image.bmp" in problem for problem in problems)
        )

    def test_missing_manifest_is_reported(self):
        problems = validate_dataset.validate_dataset(self.dataset, self.manifest)

        self.assertIn(f"Missing provenance manifest: {self.manifest}", problems)
        for player in validate_dataset.PLAYERS:
            self.assertIn(f"Missing player folder: {player}", problems)


if __name__ == "__main__":
    unittest.main(verbosity=2)
