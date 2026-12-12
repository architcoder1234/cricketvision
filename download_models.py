"""Download the pinned, compact OpenCV Zoo models with SHA-256 checks."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
USER_AGENT = "CricketFaceIdentificationEducationalDemo/1.0 (model setup)"

MODELS = {
    "face_detection_yunet_2023mar_int8.onnx": {
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar_int8.onnx",
        "sha256": "321aa5a6afabf7ecc46a3d06bfab2b579dc96eb5c3be7edd365fa04502ad9294",
        "size": 100_416,
    },
    "face_recognition_sface_2021dec_int8.onnx": {
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec_int8.onnx",
        "sha256": "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a",
        "size": 9_896_933,
    },
}

LICENSES = {
    "YUNET_LICENSE.txt": "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE",
    "SFACE_LICENSE.txt": "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/LICENSE",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=120) as response, destination.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)


def ensure_model(filename: str, metadata: dict) -> None:
    destination = MODEL_DIR / filename
    if destination.is_file() and destination.stat().st_size == metadata["size"]:
        if sha256(destination) == metadata["sha256"]:
            print(f"Verified {filename}")
            return
        print(f"Existing {filename} failed its checksum; replacing it.")

    with tempfile.NamedTemporaryFile(dir=MODEL_DIR, suffix=".download", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        fetch(metadata["url"], temporary)
        actual_size = temporary.stat().st_size
        actual_hash = sha256(temporary)
        if actual_size != metadata["size"] or actual_hash != metadata["sha256"]:
            raise RuntimeError(
                f"Integrity check failed for {filename}: size={actual_size}, "
                f"sha256={actual_hash}"
            )
        temporary.replace(destination)
        print(f"Downloaded and verified {filename} ({actual_size:,} bytes)")
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in LICENSES.items():
        path = MODEL_DIR / name
        if not path.is_file():
            fetch(url, path)
            print(f"Saved {name}")
    for filename, metadata in MODELS.items():
        ensure_model(filename, metadata)


if __name__ == "__main__":
    main()
