"""Tests that player gallery loading excludes invalid references safely."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import dataset_gallery
import validate_dataset


PLAYER_INFO = {
    player: {"name": player.replace("_", " ").title()}
    for player in validate_dataset.PLAYERS
}


class DatasetGalleryTests(unittest.TestCase):
    def test_missing_manifest_returns_empty_gallery(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            gallery, invalid_images = dataset_gallery.load_player_gallery(
                temporary_directory,
                PLAYER_INFO,
            )

        self.assertEqual(gallery, {})
        self.assertEqual(invalid_images, [])

    def test_corrupt_and_unsupported_references_are_skipped_and_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            player_folder = root / "dataset" / "virat_kohli"
            player_folder.mkdir(parents=True)
            valid_path = player_folder / "valid.png"
            Image.new("RGB", (20, 20), "white").save(valid_path)
            corrupt_path = player_folder / "corrupt.jpg"
            corrupt_path.write_bytes(b"corrupt")
            unsupported_path = player_folder / "unsupported.bmp"
            Image.new("RGB", (20, 20), "white").save(unsupported_path)

            manifest_path = root / "dataset_manifest.csv"
            rows = [
                ("dataset/virat_kohli/valid.png", "train"),
                ("dataset/virat_kohli/corrupt.jpg", "train"),
                ("dataset/virat_kohli/unsupported.bmp", "train"),
                ("dataset/virat_kohli/test.png", "test"),
            ]
            with manifest_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["image_path", "player", "split"])
                for image_path, split in rows:
                    writer.writerow([image_path, "virat_kohli", split])

            gallery, invalid_images = dataset_gallery.load_player_gallery(root, PLAYER_INFO)

        self.assertEqual(set(gallery), {"virat_kohli"})
        self.assertEqual(gallery["virat_kohli"][1], 1)
        self.assertTrue(any("corrupt.jpg" in item and "Unreadable image" in item for item in invalid_images))
        self.assertTrue(any("unsupported.bmp" in item and "Unsupported image format" in item for item in invalid_images))
        self.assertFalse(any("test.png" in item for item in invalid_images))


if __name__ == "__main__":
    unittest.main(verbosity=2)
