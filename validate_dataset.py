"""Validate dataset layout, image readability, splits, and provenance rows."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
MANIFEST_PATH = PROJECT_DIR / "dataset_manifest.csv"
PLAYERS = (
    "virat_kohli",
    "rohit_sharma",
    "ms_dhoni",
    "jasprit_bumrah",
    "hardik_pandya",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MANIFEST_FIELDS = {"image_path", "player", "source_url", "creator", "license", "download_date", "split"}


def _dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash to spot near-duplicate resized/recompressed images."""
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def validate_dataset(dataset_dir: Path = DATASET_DIR, manifest_path: Path = MANIFEST_PATH) -> list[str]:
    """Return validation problems; an empty list means ready for face checks."""
    problems = []
    manifest_path = Path(manifest_path)
    dataset_dir = Path(dataset_dir)
    if not manifest_path.is_file():
        return [f"Missing provenance manifest: {manifest_path}"]

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not MANIFEST_FIELDS.issubset(reader.fieldnames):
            return ["Manifest is missing required columns: " + ", ".join(sorted(MANIFEST_FIELDS))]
        rows = list(reader)

    entries = {}
    for line_number, row in enumerate(rows, start=2):
        rel_path = (row.get("image_path") or "").strip().replace("\\", "/")
        if not rel_path or rel_path in entries:
            problems.append(f"Manifest line {line_number}: empty or duplicate image_path.")
            continue
        entries[rel_path] = row
        for field in ("player", "source_url", "creator", "license", "download_date", "split"):
            if not (row.get(field) or "").strip():
                problems.append(f"Manifest line {line_number}: missing {field}.")
        if row.get("player") not in PLAYERS:
            problems.append(f"Manifest line {line_number}: unknown player label.")
        if row.get("split") not in {"train", "test"}:
            problems.append(f"Manifest line {line_number}: split must be train or test.")

    seen_hashes = {}
    seen_dhashes: list[tuple[str, int]] = []
    for player in PLAYERS:
        player_dir = dataset_dir / player
        if not player_dir.is_dir():
            problems.append(f"Missing player folder: {player}")
            continue
        images = [path for path in player_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
        if len(images) < 2:
            problems.append(f"{player}: found {len(images)} image(s); at least two are required.")
        splits = set()
        for image_path in images:
            rel_path = image_path.relative_to(dataset_dir.parent).as_posix()
            row = entries.get(rel_path)
            if row is None:
                problems.append(f"Image is not listed in the manifest: {rel_path}")
            elif row.get("player") != player:
                problems.append(f"Manifest player does not match folder for {rel_path}")
            else:
                splits.add(row.get("split"))
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image_for_hash:
                    dhash_val = _dhash(image_for_hash)
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    problems.append(f"Duplicate image content: {rel_path} and {seen_hashes[digest]}")
                else:
                    seen_hashes[digest] = rel_path
                    for prev_path, prev_dhash in seen_dhashes:
                        if _hamming(dhash_val, prev_dhash) <= 4:
                            problems.append(f"Near-duplicate image detected: {rel_path} and {prev_path}")
                            break
                    seen_dhashes.append((rel_path, dhash_val))
            except (OSError, UnidentifiedImageError):
                problems.append(f"Unreadable image: {rel_path}")
        if not {"train", "test"}.issubset(splits):
            problems.append(f"{player}: manifest must assign images to both train and test splits.")

    actual_paths = {
        path.relative_to(dataset_dir.parent).as_posix()
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    for extra in sorted(set(entries) - actual_paths):
        problems.append(f"Manifest image does not exist: {extra}")
    return problems


def validation_summary(dataset_dir: Path = DATASET_DIR, manifest_path: Path = MANIFEST_PATH) -> dict:
    """Return structured validation status for CLI and Streamlit reporting."""
    problems = validate_dataset(dataset_dir=dataset_dir, manifest_path=manifest_path)
    return {"valid": not problems, "problems": problems}


def inspect_image_quality(image_path: str | Path) -> dict:
    """Return resolution and simple Laplacian sharpness score for a dataset image."""
    path = Path(image_path)
    if not path.is_file():
        raise ValueError(f"Image file not found: {path}")
    try:
        with Image.open(path) as img:
            width, height = img.size
            gray = np.asarray(img.convert("L"), dtype=np.float32)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Unreadable image: {path}") from error

    # 4-neighbor discrete Laplacian variance as a lightweight sharpness indicator.
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        sharpness = 0.0
    else:
        lap = (
            gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        sharpness = float(np.var(lap))
    note = "Low resolution" if min(width, height) < 150 else "Low sharpness" if sharpness < 25.0 else "Good"
    return {
        "width": int(width),
        "height": int(height),
        "sharpness": round(sharpness, 1),
        "quality_note": note,
    }


if __name__ == "__main__":
    errors = validate_dataset()
    if errors:
        print("Dataset is not ready:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("Dataset layout and provenance manifest are valid.")
