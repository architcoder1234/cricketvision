# CricketVision — Technical Interview Q&A

## Beginner
1. **Did you train a deep face recognition model from scratch?**  
   No. CricketVision uses **pretrained** OpenCV ONNX models: YuNet (`face_detection_yunet_2023mar_int8.onnx`) for face detection and SFace (`face_recognition_sface_2021dec_int8.onnx`) for 128-D face embeddings.
2. **What is the difference between face detection and face recognition?**  
   Face detection locates bounding boxes and facial landmarks in an image (YuNet), while face recognition extracts a 128-D embedding (SFace) and compares it against stored player prototypes using cosine similarity.
3. **How does the system handle someone who is not one of the 5 cricketers?**  
   If the highest cosine similarity is below the threshold (`0.363` default), `identify_faces()` returns `None` (`Unknown`) instead of forcing a wrong player label.

## Intermediate
4. **How do you prevent train/test data leakage?**  
   `dataset_manifest.csv` assigns every image to `train` or `test`. `face_engine.build_embeddings_from_dataset()` builds gallery prototypes strictly from `train` images, and `validate_dataset.py` uses both SHA-256 and 64-bit `dHash` to detect exact and near-duplicate images across splits.
5. **Why is cosine similarity not a probability, and what is the borderline warning?**  
   Cosine similarity is the dot product of L2-normalized 128-D vectors (ranging `-1` to `1`), not a calibrated probability. When a score is within `±0.04` of the threshold, `identify_faces()` flags `borderline=True` so the user verifies manually.
6. **What happens in the Image Condition Experiments?**  
   `condition_testing.py` applies controlled brightness reduction (`0.55x`), Gaussian blur (`k=7`), and resolution downscaling (`0.4x`) to the held-out `test` images and measures real detection, accuracy, and mean similarity drops.

## Difficult
7. **Why is the `6/6` evaluation score only a smoke check?**  
   The starter dataset contains only 11 labeled player images (6 train, 5 test) and 1 unknown sample. That sample size is too small for statistically significant real-world accuracy claims.
8. **Why does `cricket_face_id` render Markdown tables instead of `st.dataframe`?**  
   `cricket_face_id` pins `numpy==1.26.4` for OpenCV compatibility, whereas `pyarrow` in this environment requires `NumPy >= 2.0`. Using Markdown tables keeps the app dependency-clean and error-free.
