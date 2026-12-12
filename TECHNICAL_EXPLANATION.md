# CricketVision — Technical Explanation & Contributions

## Architecture & Modules
- `download_models.py`: Downloads YuNet and SFace quantized ONNX models with SHA-256 verification.
- `face_engine.py`: YuNet detection, face alignment, 128-D SFace embeddings, train-only gallery prototypes, cosine similarity matching, top-3 candidates, and `±0.04` borderline flag.
- `validate_dataset.py`: Manifest schema/provenance checks, image readability, SHA-256 exact duplicates, and 64-bit `dHash` near-duplicate detection.
- `evaluate_model.py`: Held-out test + unknown evaluation outputting precision, recall, F1, accuracy, coverage, confusion matrix, and `unknown_rejection_rate`.
- `condition_testing.py`: Controlled lighting, blur, and resolution degradation experiments on held-out test images.
- `failure_logger.py` & `app.py`: SQLite failure-analysis log and 6-section Computer-Vision Lab Streamlit UI.
