# CricketVision — Student Contributions

- Integrated pretrained OpenCV YuNet and SFace ONNX models (`face_engine.py`, `download_models.py`) for CPU-only multi-face detection and 128-D embedding matching.
- Implemented strict train/test manifest separation (`dataset_manifest.csv`) and `dHash` near-duplicate validation (`validate_dataset.py`).
- Built the evaluation pipeline (`evaluate_model.py`) with precision, recall, F1, confusion matrix, and unknown-rejection metrics, plus controlled condition experiments (`condition_testing.py`).
- Designed the 6-section Computer-Vision Lab UI (`app.py`) with Similarity Explorer crop comparison, 3D PCA embedding plot, 3D flip-card gallery, SQLite Failure Analysis (`failure_logger.py`), and 13 automated unit tests.
