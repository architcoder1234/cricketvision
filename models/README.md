# Face model files

The two small quantized ONNX models used by the app are stored here. The
downloaded `.onnx` files are ignored by Git; the text license notices remain
alongside them.

| File | Role | Upstream | License | Size |
|---|---|---|---|---:|
| `face_detection_yunet_2023mar_int8.onnx` | Face detection | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT; see `YUNET_LICENSE.txt` | ~100 KB |
| `face_recognition_sface_2021dec_int8.onnx` | Face embeddings | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0; see `SFACE_LICENSE.txt` | ~9.9 MB |

The app uses OpenCV CPU inference. It does not need PyTorch, dlib, or a GPU.

## Download

From the project folder, run:

```powershell
.\.venv\Scripts\python.exe download_models.py
```

The script verifies expected SHA-256 hashes before saving. If a model is
already present and valid, it skips that download.

## Model scope

These pretrained models provide general face detection and embeddings. The
five-player dataset has only two images per identity, so matching is a
demonstration and needs a larger, properly licensed evaluation set before
any accuracy claims.
