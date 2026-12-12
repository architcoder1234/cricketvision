# Technical Interview & Architecture Notes — Cricket Face Identification (CricketVision)

## What my project actually is
It's a CPU-only face identification app for five Indian cricketers. I did not train a CNN from scratch—I used OpenCV's pretrained YuNet detector (`face_detection_yunet_2023mar_int8.onnx`) to locate faces and align them, and pretrained SFace (`face_recognition_sface_2021dec_int8.onnx`) to extract a 128-dimensional embedding vector for each face.

## How matching and unknown rejection work
- In `face_engine.py`, `build_embeddings_from_dataset()` only reads images marked `train` in `dataset_manifest.csv`, averages each player's embeddings, and L2-normalizes them. Test images are never mixed into the gallery.
- When a new photo or webcam frame comes in, SFace computes the embedding and takes the dot product (cosine similarity) against the 5 player vectors.
- If the best score is below `0.363` (adjustable in the sidebar), it labels the face `Unknown`. Cosine similarity is not a probability, and if the score is within `±0.04` of the cutoff I show a borderline warning.
- I also added `Live Webcam` (`cv2.VideoCapture(0)` + `annotate_frame()`), a Top-3 confidence bar chart, and a per-player Precision/Recall/F1 chart from `evaluate_model.py`.

## Honest limitations (for technical interviews)
- The starter dataset only has 11 labeled player images (6 train, 5 test) plus 1 unknown-person sample. Getting `6/6` on the smoke check is nice, but 1 test image per player is way too small to claim real-world accuracy.
- In `condition_testing.py`, dropping brightness (`0.55x`), rotating (`+15°`), blurring (`k=7`), or downscaling (`0.4x`) shows where SFace loses confidence. Side profiles and helmets/sunglasses are still tough.
- `pyarrow` in this environment expects NumPy 2.0+, while OpenCV uses `numpy==1.26.4`, so I avoided `st.dataframe()` and used Markdown tables instead.

## Current test status
- `validate_dataset.py` passes (checks manifest, corrupt files, SHA-256 duplicates, `dHash` near-duplicates, and resolution/sharpness).
- 17 unit & `AppTest` checks pass (`python -m unittest discover -s . -p "test_*.py" -v`), covering Live Analysis Quick-Pick buttons, Similarity Explorer, Player Gallery, and all 7 Streamlit pages cleanly.

## UI Screenshots

![CricketVision UI](reports/cricketvision_ui.png)

![CricketVision Similarity Explorer](reports/cricketvision_explorer.png)
