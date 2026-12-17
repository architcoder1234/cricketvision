"""Load only readable, manifest-listed training images for the player gallery."""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

import validate_dataset


def load_player_gallery(
    root: str | Path,
    player_info: dict[str, dict[str, str]],
) -> tuple[dict[str, tuple[bytes, int, str]], list[str]]:
    """Return gallery cards and paths excluded because their images are invalid."""
    root = Path(root)
    manifest_path = root / "dataset_manifest.csv"
    if not manifest_path.is_file():
        return {}, []

    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    except (OSError, UnicodeError, csv.Error) as error:
        return {}, [f"Could not read dataset manifest: {error}"]

    gallery: dict[str, tuple[bytes, int, str]] = {}
    invalid_images = []
    images_by_player: dict[str, list[tuple[str, bytes]]] = {}
    for row in rows:
        player = (row.get("player") or "").strip()
        relative_path = (row.get("image_path") or "").strip()
        if (
            (row.get("split") or "").strip().lower() != "train"
            or player not in player_info
        ):
            continue
        if not relative_path:
            invalid_images.append(f"Manifest row for {player}: missing image_path.")
            continue

        image_path = root / relative_path
        try:
            image_path.resolve().relative_to((root / "dataset").resolve())
        except ValueError:
            invalid_images.append(f"{relative_path}: image path is outside the dataset directory.")
            continue
        error = validate_dataset.image_file_error(image_path)
        if error:
            invalid_images.append(f"{relative_path}: {error}")
            continue

        try:
            with Image.open(image_path) as image:
                padded = ImageOps.pad(
                    image.convert("RGB"),
                    (256, 256),
                    color=(17, 24, 39),
                    centering=(0.5, 0.35),
                )
                buffer = BytesIO()
                padded.save(buffer, format="JPEG", quality=88)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            invalid_images.append(f"{relative_path}: {error}")
            continue
        images_by_player.setdefault(player, []).append((relative_path, buffer.getvalue()))

    for player, images in images_by_player.items():
        images.sort(key=lambda item: item[0])
        gallery[player] = (
            images[0][1],
            len(images),
            player_info[player]["name"],
        )
    return gallery, invalid_images
