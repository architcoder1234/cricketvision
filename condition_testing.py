"""Test held-out images under worse lighting, rotation, blur, and lower resolution."""
# TODO: add partial occlusion (e.g. sunglasses/mask crop) test later

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

import face_engine


ROOT = Path(__file__).resolve().parent


def _apply_condition(rgb: np.ndarray, condition: str) -> np.ndarray:
    if condition == "Original":
        return rgb
    if condition == "Low Brightness (0.55x)":
        return np.clip(rgb.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    if condition == "Gaussian Blur (k=7)":
        return cv2.GaussianBlur(rgb, (7, 7), 0)
    if condition == "Low Resolution (0.4x)":
        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (max(24, int(w * 0.4)), max(24, int(h * 0.4))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if condition == "Rotated (+15°)":
        h, w = rgb.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 1.0)
        return cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(f"Unknown condition: {condition}")


def run_condition_experiments(
    known_faces: dict[str, np.ndarray],
    threshold: float = face_engine.MIN_COSINE_SIMILARITY,
    manifest_path: Path = ROOT / "dataset_manifest.csv",
) -> list[dict]:
    """Evaluate held-out test images under controlled lighting, angle, blur, and resolution changes."""
    if not manifest_path.is_file():
        return []

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        test_rows = [
            row for row in csv.DictReader(file)
            if (row.get("split") or "").strip().lower() == "test"
            and (ROOT / row.get("image_path", "")).is_file()
        ]

    conditions = [
        "Original",
        "Low Brightness (0.55x)",
        "Rotated (+15°)",
        "Gaussian Blur (k=7)",
        "Low Resolution (0.4x)",
    ]
    summary_rows: list[dict] = []

    for cond in conditions:
        total = 0
        correct = 0
        detected = 0
        sims: list[float] = []

        for row in test_rows:
            img_path = ROOT / row["image_path"]
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            modified = _apply_condition(rgb, cond)
            matches = face_engine.identify_faces(modified, known_faces, threshold=threshold)
            total += 1
            if matches:
                detected += 1
                largest = max(matches, key=lambda m: m["box"][2] * m["box"][3])
                if largest["similarity"] is not None:
                    sims.append(float(largest["similarity"]))
                if largest["name"] == row["player"]:
                    correct += 1

        summary_rows.append({
            "Condition": cond,
            "Test Images": total,
            "Faces Detected": detected,
            "Correct Matches": correct,
            "Accuracy": round(correct / total, 3) if total else 0.0,
            "Mean Similarity": round(sum(sims) / len(sims), 3) if sims else 0.0,
        })

    return summary_rows
