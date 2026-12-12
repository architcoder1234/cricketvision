"""Face detection and embedding matching using OpenCV YuNet and SFace."""
# TODO: try averaging more than 2 training photos per player when I collect better images

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DETECTOR_PATH = MODEL_DIR / "face_detection_yunet_2023mar_int8.onnx"
RECOGNIZER_PATH = MODEL_DIR / "face_recognition_sface_2021dec_int8.onnx"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# OpenCV's SFace cosine score is calibrated as a similarity. 0.363 is its
# commonly cited same-identity threshold; keep the threshold configurable.
MIN_COSINE_SIMILARITY = 0.363
BORDERLINE_MARGIN = 0.04
_DETECTOR = None
_RECOGNIZER = None


@dataclass(frozen=True)
class DetectedFace:
    """One detected face and its location in the uploaded image."""

    box: tuple[int, int, int, int]
    embedding: np.ndarray
    detector_score: float


def models_available() -> bool:
    return DETECTOR_PATH.is_file() and RECOGNIZER_PATH.is_file()


def _create_models(image: np.ndarray):
    global _DETECTOR, _RECOGNIZER
    if not models_available():
        missing = [p.name for p in (DETECTOR_PATH, RECOGNIZER_PATH) if not p.is_file()]
        raise FileNotFoundError(
            "Missing ONNX model file(s): " + ", ".join(missing)
            + ". Download the models listed in models/README.md."
        )
    if _DETECTOR is None:
        _DETECTOR = cv2.FaceDetectorYN.create(
            str(DETECTOR_PATH), "", (320, 320), 0.75, 0.3, 5000
        )
    if _RECOGNIZER is None:
        _RECOGNIZER = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
    height, width = image.shape[:2]
    _DETECTOR.setInputSize((width, height))
    return _DETECTOR, _RECOGNIZER


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """Normalize an RGB or grayscale image into contiguous uint8 BGR."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("Expected a grayscale, RGB, or RGBA image.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def detect_faces(image_array: np.ndarray) -> list[DetectedFace]:
    """Find every face and return aligned SFace embeddings and pixel boxes."""
    image = _as_bgr(image_array)
    detector, recognizer = _create_models(image)
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        return []

    height, width = image.shape[:2]
    detections = []
    for face in faces:
        aligned = recognizer.alignCrop(image, face)
        feature = np.asarray(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            continue
        x, y, w, h = np.rint(face[:4]).astype(int)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        detections.append(DetectedFace(
            box=(x0, y0, x1 - x0, y1 - y0),
            embedding=feature / norm,
            detector_score=float(face[-1]),
        ))
    return detections


def _iter_images(directory: Path) -> Iterable[Path]:
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def build_embeddings_from_dataset(dataset_dir: str | Path) -> dict[str, np.ndarray]:
    """Build normalized identity prototypes using manifest train images only."""
    dataset_dir = Path(dataset_dir)
    embeddings: dict[str, np.ndarray] = {}
    if not dataset_dir.is_dir():
        return embeddings

    manifest = dataset_dir.parent / "dataset_manifest.csv"
    if not manifest.is_file():
        return embeddings
    with manifest.open("r", encoding="utf-8-sig", newline="") as file:
        train_rows = [
            row for row in csv.DictReader(file)
            if (row.get("split") or "").strip().lower() == "train"
        ]

    files_by_player: dict[str, list[Path]] = {}
    for row in train_rows:
        relative = (row.get("image_path") or "").strip().replace("\\", "/")
        player = (row.get("player") or "").strip()
        path = dataset_dir.parent / Path(relative)
        if player and path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            files_by_player.setdefault(player, []).append(path)

    for player_name, image_paths in sorted(files_by_player.items()):
        vectors = []
        for path in sorted(set(image_paths)):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            try:
                found = detect_faces(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            except (cv2.error, ValueError):
                continue
            if not found:
                continue
            # Training samples may contain multiple people; use the largest face.
            largest = max(found, key=lambda item: item.box[2] * item.box[3])
            vectors.append(largest.embedding)
        if vectors:
            prototype = np.mean(vectors, axis=0)
            norm = float(np.linalg.norm(prototype))
            if norm > 1e-12:
                embeddings[player_name] = (prototype / norm).astype(np.float32)
    return embeddings


def save_embeddings(embeddings: dict[str, np.ndarray], path: str | Path) -> None:
    """Write the small embedding cache as a compressed NumPy archive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(vector, dtype=np.float32) for name, vector in embeddings.items()}
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    """Read a NumPy embedding archive without enabling pickle loading."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name], dtype=np.float32) for name in archive.files}


def identify_faces(
    image_array: np.ndarray,
    known_faces: dict[str, np.ndarray],
    threshold: float = MIN_COSINE_SIMILARITY,
) -> list[dict]:
    """Identify all detected faces, returning unknown for weak matches."""
    detections = detect_faces(image_array)
    if not known_faces:
        return [{"box": face.box, "name": None, "similarity": None,
                 "detector_score": face.detector_score} for face in detections]

    names = list(known_faces)
    prototypes = np.stack([known_faces[name] for name in names]).astype(np.float32)
    results = []
    for face in detections:
        similarities = prototypes @ face.embedding
        ranked = np.argsort(similarities)[::-1]
        best_index = int(ranked[0])
        similarity = float(similarities[best_index])
        name = names[best_index] if similarity >= threshold else None
        top_matches = [
            {"name": names[int(idx)], "similarity": float(similarities[int(idx)])}
            for idx in ranked[:3]
        ]
        results.append({
            "box": face.box,
            "name": name,
            "similarity": similarity,
            "detector_score": face.detector_score,
            "borderline": abs(similarity - threshold) <= BORDERLINE_MARGIN,
            "top_matches": top_matches,
        })
    return results


def identify(image_array: np.ndarray, known_faces: dict[str, np.ndarray]):
    """Compatibility helper returning the largest face's prediction or None."""
    matches = identify_faces(image_array, known_faces)
    if not matches:
        return None
    result = max(matches, key=lambda item: item["box"][2] * item["box"][3])
    return result["name"], result["similarity"], result["box"]


def annotate_frame(
    rgb_frame: np.ndarray,
    matches: list[dict],
    players_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Draw bounding boxes, player labels, and similarity scores onto an RGB frame."""
    annotated = rgb_frame.copy()
    names_map = players_map or {}
    for idx, res in enumerate(matches, start=1):
        x, y, w, h = res["box"]
        name = res.get("name")
        sim = res.get("similarity")
        label = names_map.get(name, name) if name else "Unknown"
        sim_txt = f" {sim:.2f}" if isinstance(sim, (int, float)) else ""
        text = f"#{idx} {label}{sim_txt}"
        color = (34, 197, 94) if name else (239, 68, 68)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            text,
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated
