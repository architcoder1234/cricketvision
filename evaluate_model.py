"""Evaluate the face matcher using only manifest train/test assignments.

This reports a tiny known/unknown smoke check. It is not a statistically
meaningful accuracy estimate because the starter dataset has one test photo
per identity and only one out-of-gallery person.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import face_engine


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset_manifest.csv"
UNKNOWN_MANIFEST = ROOT / "evaluation_samples" / "manifest.csv"


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"image_path", "player", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must have columns: {', '.join(sorted(required))}")
    return rows


def _embedding_for(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    faces = face_engine.detect_faces(rgb)
    if not faces:
        return None
    largest = max(faces, key=lambda face: face.box[2] * face.box[3])
    return largest.embedding


def run_evaluation(
    manifest_path: Path = MANIFEST,
    unknown_manifest_path: Path = UNKNOWN_MANIFEST,
    threshold: float = face_engine.MIN_COSINE_SIMILARITY,
) -> tuple[list[dict], dict[str, object]]:
    rows = _read_manifest(manifest_path)
    training = [row for row in rows if row["split"].strip().lower() == "train"]
    testing = [row for row in rows if row["split"].strip().lower() == "test"]
    if not training or not testing:
        raise ValueError("Manifest needs at least one train and one test image.")

    unknown_rows = []
    if unknown_manifest_path.is_file():
        with unknown_manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
            unknown_rows = list(csv.DictReader(file))
        required_unknown = {"image_path", "expected", "source_url", "creator", "license"}
        if unknown_rows and not required_unknown.issubset(unknown_rows[0]):
            raise ValueError(
                f"{unknown_manifest_path} must have columns: "
                f"{', '.join(sorted(required_unknown))}"
            )
        for row in unknown_rows:
            if row["expected"].strip().lower() != "unknown":
                raise ValueError("Unknown sample manifest rows must use expected=Unknown.")
            row["player"] = "Unknown"
            row["split"] = "unknown_test"
            testing.append(row)

    prototypes: dict[str, list[np.ndarray]] = {}
    train_counts: dict[str, int] = {}
    for row in training:
        label = row["player"].strip()
        vector = _embedding_for(ROOT / row["image_path"])
        if vector is None:
            print(f"Warning: no face found in training image {row['image_path']}")
            continue
        prototypes.setdefault(label, []).append(vector)

    normalized: dict[str, np.ndarray] = {}
    for label, vectors in prototypes.items():
        train_counts[label] = len(vectors)
        mean_vector = np.mean(vectors, axis=0)
        norm = float(np.linalg.norm(mean_vector))
        if norm > 1e-12:
            normalized[label] = (mean_vector / norm).astype(np.float32)
    if not normalized:
        raise ValueError("No usable faces found in the training split.")

    results = []
    for row in testing:
        expected = row["player"].strip()
        vector = _embedding_for(ROOT / row["image_path"])
        predicted = "NoFace"
        similarity = ""
        if vector is not None:
            names = list(normalized)
            scores = np.stack([normalized[name] for name in names]) @ vector
            best = int(np.argmax(scores))
            similarity = f"{float(scores[best]):.6f}"
            predicted = names[best] if float(scores[best]) >= threshold else "Unknown"
        results.append({
            "image_path": row["image_path"],
            "expected": expected,
            "predicted": predicted,
            "similarity": similarity,
            "correct": bool(predicted == expected),
            "train_images_for_player": train_counts.get(expected, 0),
        })

    attempted = len(results)
    accepted = sum(item["predicted"] not in {"Unknown", "NoFace"} for item in results)
    correct = sum(item["correct"] for item in results)
    unknown_rows = [row for row in results if row["expected"] == "Unknown"]
    unknown_rejected = sum(row["predicted"] == "Unknown" for row in unknown_rows)
    summary = {
        "test_images": attempted,
        "known_identity_test_images": sum(row["expected"] != "Unknown" for row in results),
        "unknown_identity_test_images": len(unknown_rows),
        "recognized_images": accepted,
        "correct_images": correct,
        "unknown_or_rejected": attempted - accepted,
        "unknown_rejection_rate": (unknown_rejected / len(unknown_rows)) if unknown_rows else None,
        "no_face_detected": sum(item["predicted"] == "NoFace" for item in results),
        "accuracy": correct / attempted if attempted else 0.0,
        "coverage": accepted / attempted if attempted else 0.0,
        "threshold": threshold,
    }
    return results, summary


def make_per_player_summary(results: list[dict]) -> list[dict]:
    """Summarize support, precision, recall, F1, rejection count, and coverage."""
    names = sorted({row["expected"] for row in results})
    summary = []
    for name in names:
        class_rows = [row for row in results if row["expected"] == name]
        support = len(class_rows)
        tp = sum(row["predicted"] == name for row in class_rows)
        fp = sum(row["predicted"] == name and row["expected"] != name for row in results)
        fn = support - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        recognized = sum(row["predicted"] not in {"Unknown", "NoFace"} for row in class_rows)
        summary.append({
            "player": name,
            "test_images": support,
            "correct": tp,
            "precision": f"{precision:.4f}",
            "recall": f"{recall:.4f}",
            "f1": f"{f1:.4f}",
            "accuracy": f"{tp / support:.4f}" if support else "0.0000",
            "recognized": recognized,
            "unknown_or_rejected": support - recognized,
            "coverage": f"{recognized / support:.4f}" if support else "0.0000",
        })
    return summary


def make_confusion_matrix(results: list[dict]) -> tuple[list[str], list[list[int]]]:
    """Count actual-vs-predicted outcomes, retaining Unknown as a column."""
    actual_labels = sorted({row["expected"] for row in results})
    known_labels = sorted({name for name in actual_labels if name != "Unknown"})
    predicted_labels = known_labels + ["Unknown", "NoFace"]
    matrix = [[0 for _ in predicted_labels] for _ in actual_labels]
    actual_indexes = {name: index for index, name in enumerate(actual_labels)}
    predicted_indexes = {name: index for index, name in enumerate(predicted_labels)}
    for row in results:
        actual = row["expected"]
        predicted = row["predicted"]
        if predicted not in predicted_indexes:
            predicted = "NoFace"
        matrix[actual_indexes[actual]][predicted_indexes[predicted]] += 1
    return predicted_labels, matrix


def write_reports(results: list[dict], summary: dict[str, object], output_path: Path) -> dict[str, Path]:
    """Write detail, per-player, confusion-matrix, and aggregate reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem
    paths = {
        "details": output_path,
        "per_player": output_path.with_name(f"{stem}_per_player.csv"),
        "confusion_matrix": output_path.with_name(f"{stem}_confusion_matrix.csv"),
        "summary": output_path.with_name(f"{stem}_summary.json"),
    }
    with paths["details"].open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    per_player = make_per_player_summary(results)
    with paths["per_player"].open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_player[0]))
        writer.writeheader()
        writer.writerows(per_player)

    predicted_labels, matrix = make_confusion_matrix(results)
    with paths["confusion_matrix"].open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual \\ predicted", *predicted_labels])
        for actual, counts in zip(sorted({row["expected"] for row in results}), matrix):
            writer.writerow([actual, *counts])

    summary["limitations"] = (
        "One held-out image per known player and a single unknown-person image; "
        "not a reliable accuracy estimate."
    )
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports" / "face_id_evaluation.csv",
        help="CSV output path (default: reports/face_id_evaluation.csv)",
    )
    parser.add_argument(
        "--threshold", type=float, default=face_engine.MIN_COSINE_SIMILARITY,
        help=f"Minimum cosine similarity to accept a match (default: {face_engine.MIN_COSINE_SIMILARITY})",
    )
    parser.add_argument(
        "--unknown-manifest", type=Path, default=UNKNOWN_MANIFEST,
        help="CSV of out-of-gallery faces (default: evaluation_samples/manifest.csv)",
    )
    args = parser.parse_args()
    results, summary = run_evaluation(unknown_manifest_path=args.unknown_manifest, threshold=args.threshold)
    paths = write_reports(results, summary, args.output)
    print("Held-out image results:")
    for item in results:
        mark = "PASS" if item["correct"] else "CHECK"
        print(
            f"{mark:5} expected={item['expected']:16} "
            f"predicted={item['predicted']:16} similarity={item['similarity'] or 'n/a':>8} "
            f"{item['image_path']}"
        )
    print(
        f"\nSummary: {summary['correct_images']}/{summary['test_images']} correct; "
        f"{summary['recognized_images']} recognized; "
        f"{summary['unknown_or_rejected']} unknown/rejected."
    )
    print("Per-player summary:")
    for item in make_per_player_summary(results):
        print(
            f"  {item['player']:16} accuracy={item['accuracy']} "
            f"coverage={item['coverage']} ({item['correct']}/{item['test_images']})"
        )
    print("Confusion matrix (rows=actual, columns=predicted):")
    predicted_labels, matrix = make_confusion_matrix(results)
    print("  actual \\ predicted | " + " | ".join(predicted_labels))
    for label, counts in zip(sorted({row["expected"] for row in results}), matrix):
        print(f"  {label:20} | " + " | ".join(str(count) for count in counts))
    print("Reports:")
    for kind, path in paths.items():
        print(f"  {kind}: {path.resolve()}")
    print("This tiny set is a smoke check, not a reliable accuracy estimate.")


if __name__ == "__main__":
    main()
