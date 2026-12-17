"""Validate dataset layout, image readability, splits, and provenance rows."""

import csv
import hashlib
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


def image_file_error(image_path: str | Path) -> str | None:
    """Return a useful validation error when a file is missing, unsupported, or unreadable."""
    path = Path(image_path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return f"Unsupported image format: {path.suffix or '(no extension)'}"
    if not path.is_file():
        return "Image file is missing."
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        return f"Unreadable image: {error}"
    return None


def validate_dataset(dataset_dir: Path = DATASET_DIR, manifest_path: Path = MANIFEST_PATH) -> list[str]:
    """Return validation problems; an empty list means ready for face checks."""
    problems = []
    manifest_path = Path(manifest_path)
    dataset_dir = Path(dataset_dir)
    rows = []
    if not manifest_path.is_file():
        problems.append(f"Missing provenance manifest: {manifest_path}")
    else:
        try:
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if not reader.fieldnames or not MANIFEST_FIELDS.issubset(reader.fieldnames):
                    problems.append(
                        "Manifest is missing required columns: "
                        + ", ".join(sorted(MANIFEST_FIELDS))
                    )
                else:
                    rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as error:
            problems.append(f"Could not read dataset manifest: {error}")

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
        if Path(rel_path).suffix.lower() not in IMAGE_SUFFIXES:
            problems.append(
                f"Manifest line {line_number}: unsupported image format for {rel_path}."
            )

    seen_hashes = {}
    seen_dhashes: list[tuple[str, int]] = []
    for player in PLAYERS:
        player_dir = dataset_dir / player
        if not player_dir.is_dir():
            problems.append(f"Missing player folder: {player}")
            continue
        files = [path for path in player_dir.iterdir() if path.is_file()]
        for path in files:
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                relative_path = path.relative_to(dataset_dir.parent).as_posix()
                problems.append(
                    f"Unsupported image format: {relative_path}"
                )
                if relative_path not in entries:
                    problems.append(f"Image is not listed in the manifest: {relative_path}")
        images = [path for path in files if path.suffix.lower() in IMAGE_SUFFIXES]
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
            image_error = image_file_error(image_path)
            if image_error:
                problems.append(f"{image_error}: {rel_path}")
                continue
            try:
                with Image.open(image_path) as image:
                    image_for_hash = image.copy()
                with image_for_hash:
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
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
                problems.append(f"Unreadable image: {rel_path}")
        if not {"train", "test"}.issubset(splits):
            problems.append(f"{player}: manifest must assign images to both train and test splits.")

    actual_paths = {
        path.relative_to(dataset_dir.parent).as_posix()
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    for extra in sorted(set(entries) - actual_paths):
        candidate = dataset_dir.parent / extra
        if not candidate.is_file():
            problems.append(f"Manifest image does not exist: {extra}")
        elif Path(extra).suffix.lower() not in IMAGE_SUFFIXES:
            problems.append(f"Unsupported image format: {extra}")
        else:
            try:
                candidate.resolve().relative_to(dataset_dir.resolve())
            except ValueError:
                problems.append(f"Manifest image is outside the dataset directory: {extra}")
    return list(dict.fromkeys(problems))


def validation_summary(dataset_dir: Path = DATASET_DIR, manifest_path: Path = MANIFEST_PATH) -> dict:
    """Return structured validation status for CLI and Streamlit reporting."""
    problems = validate_dataset(dataset_dir=dataset_dir, manifest_path=manifest_path)
    return {"valid": not problems, "problems": problems}


def inspect_image_quality(image_path: str | Path) -> dict:
    """Return resolution and simple Laplacian sharpness score for a dataset image."""
    path = Path(image_path)
    image_error = image_file_error(path)
    if image_error:
        raise ValueError(f"{image_error}: {path}")
    try:
        with Image.open(path) as img:
            width, height = img.size
            gray = np.asarray(img.convert("L"), dtype=np.float32)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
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
